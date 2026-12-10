/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/Label.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <stdexcept>
#include <utility>

namespace cctag {
namespace portable {

namespace {

constexpr int max_levels = 8;

/// A step from a pixel to one of its neighbours
struct Offset {
    int dx;
    int dy;
};

/// The neighbours that come before a pixel in scan order: left and the three above. The other four
/// neighbours unite with the pixel themselves.
constexpr Offset earlier_neighbours[] = {{-1, 0}, {-1, -1}, {0, -1}, {1, -1}};

/// A pixel by its frame index, and by its column and row in a level of the given width
struct Pixel {
    int i;
    int x;
    int y;
    int width;

    /// Whether the earlier neighbour at offset is in the same level
    bool has_neighbour(Offset offset) const {
        const int neighbour_x = x + offset.dx;
        return neighbour_x >= 0 && neighbour_x < width && y + offset.dy >= 0;
    }

    /// The frame index of the neighbour at offset
    int neighbour(Offset offset) const {
        return i + offset.dy * width + offset.dx;
    }
};

/// Where every level starts in the frame, and how wide it is
struct Layout {
    int level_count;
    int first_index[max_levels];
    int width[max_levels];

    /// The pixel at frame index i. Tests every level instead of searching for the right one, since
    /// indexing the arrays by a run-time level is slower
    Pixel locate(int i) const {
        int level_start = 0;
        int level_width = width[0];

#pragma unroll
        for (int level = 1; level < max_levels; ++level) {
            if (level < level_count && i >= first_index[level]) {
                level_start = first_index[level];
                level_width = width[level];
            }
        }

        const int index_in_level = i - level_start;
        return {i, index_in_level % level_width, index_in_level / level_width, level_width};
    }
};

Layout layout_of(const Levels<Mark>& map) {
    if (map.count() > max_levels) {
        throw std::invalid_argument("hysteresis: more pyramid levels than max_levels");
    }

    auto layout = Layout{};
    layout.level_count = map.count();
    for (int level = 0; level < layout.level_count; ++level) {
        layout.first_index[level] = map.first_index(level);
        layout.width[level] = map[level].width;
    }
    return layout;
}

using Atomic =
    sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;

/// The union-find forest of the edge pixels of the whole frame
struct Forest {
    Mark* map;
    std::int32_t* parent;

    bool is_edge(int i) const {
        return map[i] != Mark::none;
    }

    /// Whether pixel a ranks before pixel b
    bool ranks_before(int a, int b) const {
        const bool a_strong = map[a] == Mark::strong;
        const bool b_strong = map[b] == Mark::strong;
        return a_strong != b_strong ? a_strong : a < b;
    }

    /// The root of the tree of i. Points every node on the way at its grandparent, which keeps the
    /// trees shallow. Any ancestor is a valid parent, so racing with other work-items is safe.
    int root(int i) const {
        while (true) {
            const int next = parent[i];
            if (next == i) {
                return i;
            }

            const int grandparent = parent[next];
            parent[i] = grandparent;
            i = grandparent;
        }
    }

    /// Makes the root that ranks first the parent of the other one. Starts over from the new
    /// roots if the other one got a parent in the meantime.
    void unite(int a, int b) const {
        while (true) {
            a = root(a);
            b = root(b);

            if (a == b) {
                return;
            }

            if (ranks_before(b, a)) {
                std::swap(a, b);
            }

            int expected = b;
            if (Atomic(parent[b]).compare_exchange_strong(expected, a)) {
                return;
            }
        }
    }
};

} // namespace

// Runs canny hysteresis on the map of every level: a weak pixel becomes `strong` if it is
// 8-connected to a strong pixel through weak pixels.
// Uses the GPU union-find of Oliveira and Lotufo (2010).
// Passes:
// 1. Unite every edge pixel with its edge neighbours, so connected pixels end up in one tree
// 2. Give every weak pixel the mark of its root
// Both steps are one launch for all levels.
//
// Sources:
// - Oliveira and Lotufo, "A Study on Connected Components Labeling Algorithms Using GPUs"
// - Bolelli et al., "A State-of-the-Art Review With Code About Connected Components Labeling on
//   GPUs", https://doi.org/10.1109/tpds.2024.3434357
// - Jaiganesh and Burtscher, "A High-Performance Connected Components Implementation for GPUs",
//   https://doi.org/10.1145/3208040.3208041
void hysteresis(sycl::queue& queue, Levels<Mark>& map, Levels<std::int32_t>& parent) {
    const Label label("hysteresis");
    const auto layout = layout_of(map);

    // The map and forest of the whole frame
    const auto forest = Forest{map.data(), parent.data()};
    const auto size = map.size();

    // Pass 1: unites connected weak and strong pixels into trees
    // Parallel for all pixels of all levels
    queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
        const int i = id[0];
        if (!forest.is_edge(i)) {
            return;
        }

        const Pixel pixel = layout.locate(i);
        for (const Offset offset : earlier_neighbours) {
            if (pixel.has_neighbour(offset) && forest.is_edge(pixel.neighbour(offset))) {
                forest.unite(i, pixel.neighbour(offset));
            }
        }
    });

    // Pass 2: changes weak pixels to be strong if their root is strong
    // Parallel for all pixels of all levels
    queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
        const int i = id[0];

        if (forest.map[i] == Mark::weak) {
            forest.map[i] = forest.map[forest.root(i)];
        }
    });
}

} // namespace portable
} // namespace cctag
