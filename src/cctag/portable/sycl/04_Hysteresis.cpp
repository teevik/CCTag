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

/// Left and the three above. The other four neighbours unite with the pixel themselves.
constexpr Offset earlier_neighbours[] = {{-1, 0}, {-1, -1}, {0, -1}, {1, -1}};

/// A pixel by its frame index, and by its column and row in a level of the given width
struct Pixel {
    int i;
    int x;
    int y;
    int width;

    /// Whether the neighbour at an earlier offset is in the same level
    bool has(Offset offset) const {
        const int nx = x + offset.dx;
        return nx >= 0 && nx < width && y + offset.dy >= 0;
    }

    /// The frame index of the neighbour at offset
    int at(Offset offset) const {
        return i + offset.dy * width + offset.dx;
    }
};

/// Where every level starts in the frame, and how wide it is
struct Layout {
    int count;
    int first[max_levels];
    int width[max_levels];

    /// The pixel at frame index i. Picks the level with selects, since indexing the arrays by a
    /// run-time level is slower
    Pixel locate(int i) const {
        int start = 0;
        int level_width = width[0];

#pragma unroll
        for (int level = 1; level < max_levels; ++level) {
            if (level < count && i >= first[level]) {
                start = first[level];
                level_width = width[level];
            }
        }

        const int offset = i - start;
        return {i, offset % level_width, offset / level_width, level_width};
    }
};

Layout layout_of(std::span<const Level> levels) {
    if (levels.size() > max_levels) {
        throw std::invalid_argument("hysteresis: more pyramid levels than max_levels");
    }

    auto layout = Layout{};
    layout.count = levels.size();
    for (int i = 0; i < layout.count; ++i) {
        layout.first[i] = levels[i].first;
        layout.width[i] = levels[i].width;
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
// Uses union-find algorithm from Bolelli et al. (2024):
// - Every edge pixel is a node, and `parent` holds the frame index of its parent
// - A root is its own parent, which suppress has made every edge pixel
// - A parent ranks before its children: strong before weak, then the lower frame index. So the
//   root of a tree is strong if any pixel of the tree is
// Passes:
// 1. Unite every edge pixel with its edge neighbours, so connected pixels end up in one tree
// 2. Give every weak pixel the mark of its root
// Both steps are one launch for all levels.
void hysteresis(sycl::queue& queue, std::span<const Level> levels) {
    const Label label("hysteresis");
    const auto layout = layout_of(levels);

    // The map and forest of the whole frame
    Mark* map = levels.front().map;
    const auto forest = Forest{map, levels.front().parent};
    const auto size = std::size_t(levels.back().first) + levels.back().size();

    // Pass 1: Groups weak/strong pixels in unions
    // Parallel for all pixels of all levels
    queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
        const int i = id[0];
        if (!forest.is_edge(i)) {
            return;
        }

        const Pixel pixel = layout.locate(i);
        for (const Offset offset : earlier_neighbours) {
            if (pixel.has(offset) && forest.is_edge(pixel.at(offset))) {
                forest.unite(i, pixel.at(offset));
            }
        }
    });

    // Pass 2: changes weak pixels to be strong if their root is strong
    // Parallel for all pixels of all levels
    queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
        const int i = id[0];

        if (map[i] == Mark::weak) {
            map[i] = map[forest.root(i)];
        }
    });
}

} // namespace portable
} // namespace cctag
