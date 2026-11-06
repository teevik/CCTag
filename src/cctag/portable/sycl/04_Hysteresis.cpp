/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/sycl/Stages.hpp>

#include <stdexcept>
#include <utility>

namespace cctag {
namespace portable {

namespace {

constexpr int max_levels = 8;

/// Where every level starts in the frame, and how wide it is
struct Layout {
    int count;
    int first[max_levels];
    int width[max_levels];
};

/// The column and row of a pixel in its level, and the width of that level
struct Position {
    int x;
    int y;
    int width;
};

/// The position of the pixel at frame index i
Position locate(const Layout& layout, int i) {
    int first = 0;
    int width = layout.width[0];

#pragma unroll
    for (int level = 1; level < max_levels; ++level) {
        if (level < layout.count && i >= layout.first[level]) {
            first = layout.first[level];
            width = layout.width[level];
        }
    }

    const int offset = i - first;
    return {offset % width, offset / width, width};
}

} // namespace

// Runs canny hysteresis on the map of every level: a weak pixel becomes `strong` if it is
// 8-connected to a strong pixel through weak pixels.
// Uses union-find algorithm from Bolelli et al. (2024):
// - Every edge pixel is a node, and `parent` holds the frame index of its parent
// - A root is its own parent
// - A parent ranks before its children: strong before weak, then the lower frame index. So the
//   root of a tree is strong if any pixel of the tree is
// Passes:
// 1. Make every pixel its own root
// 2. Unite every edge pixel with its edge neighbours, so connected pixels end up in one tree
// 3. Give every weak pixel the mark of its root
// Every step is one launch for all levels.
void hysteresis(sycl::queue& queue, std::span<const Level> levels) {
    if (levels.size() > max_levels) {
        throw std::invalid_argument("hysteresis: more pyramid levels than max_levels");
    }

    auto layout = Layout{};
    layout.count = levels.size();
    for (int i = 0; i < layout.count; ++i) {
        layout.first[i] = levels[i].first;
        layout.width[i] = levels[i].width;
    }

    // The map and forest of the whole frame
    auto map = levels.front().map;
    auto parent = levels.front().parent;
    const auto size = (std::size_t)levels.back().first + levels.back().size();

    using Atomic =
        sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;

    // Whether pixel a ranks before pixel b
    const auto ranks_before = [=](int a, int b) -> bool {
        const bool a_strong = map[a] == Mark::strong;
        const bool b_strong = map[b] == Mark::strong;
        return a_strong != b_strong ? a_strong : a < b;
    };

    // The root of the tree of i. Points every node on the way at its grandparent, which keeps the
    // trees shallow. Any ancestor is a valid parent, so racing with other work-items is safe.
    const auto find = [=](int i) -> int {
        while (true) {
            const int next = parent[i];
            if (next == i) {
                return i;
            }

            const int grandparent = parent[next];
            parent[i] = grandparent;
            i = grandparent;
        }
    };

    // Makes the root that ranks first the parent of the other one. Starts over from the new
    // roots if the other one got a parent in the meantime.
    const auto unite = [=](int a, int b) {
        while (true) {
            a = find(a);
            b = find(b);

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
    };

    // Pass 1: Every pixel starts as its own root
    queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
        const int i = id[0];
        parent[i] = i;
    });

    // Pass 2: Groups weak/strong pixels in unions
    queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
        const int i = id[0];
        if (map[i] == Mark::none) {
            return;
        }

        // Left and the three above. The other four neighbours unite with this pixel themselves.
        const auto position = locate(layout, i);
        if (position.x > 0 && map[i - 1] != Mark::none) {
            unite(i, i - 1);
        }

        if (position.y == 0) {
            return;
        }
        for (int u = -1; u <= 1; ++u) {
            const int j = i - position.width + u;
            const bool inside = position.x + u >= 0 && position.x + u < position.width;

            if (inside && map[j] != Mark::none) {
                unite(i, j);
            }
        }
    });

    // Pass 3: changes weak pixels to be strong if their root is strong
    queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
        const int i = id[0];

        if (map[i] == Mark::weak) {
            map[i] = map[find(i)];
        }
    });
}

} // namespace portable
} // namespace cctag
