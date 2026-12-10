/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/Label.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <array>

namespace cctag {
namespace portable {

namespace {

/// Whether an edge pixel stays, indexed by which of its 8 neighbours are edges. Bit 0 is the
/// neighbour above, the next bits go clockwise
struct Table {
    std::array<std::uint8_t, 256> keep;
};

// The tables of the two passes. Copied from cuda/frame_05_thin.cu, they keep the same pixels as
// lutthin1 and lutthin2 in filter/thinning.cpp
// clang-format off
constexpr Table first_table{{
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1,
    1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1,
    1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1,
    1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1,
    0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1,
}};
constexpr Table second_table{{
    1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0,
    1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0,
    1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
}};
// clang-format on

/// 255 if the pixel in row y, column x of `in` is an edge, a pixel equal to `edge`, that the table
/// keeps, else 0
template <typename T>
std::uint8_t thinned(const Plane<const T> in, const T edge, const Table& table, int y, int x) {
    const bool is_border = x == 0 || y == 0 || x == int(in.width) - 1 || y == int(in.height) - 1;
    if (is_border || in[y, x] != edge) {
        return 0;
    }

    const auto is_edge = [&](int y, int x) -> int { return in[y, x] == edge; };

    const int neighbours = is_edge(y - 1, x)
        | is_edge(y - 1, x + 1) << 1
        | is_edge(y, x + 1) << 2
        | is_edge(y + 1, x + 1) << 3
        | is_edge(y + 1, x) << 4
        | is_edge(y + 1, x - 1) << 5
        | is_edge(y, x - 1) << 6
        | is_edge(y - 1, x - 1) << 7;

    return table.keep[neighbours] ? 255 : 0;
}

// Thins the strong pixels of `map` to lines one pixel wide, storing them in `edges`
// Steps:
// 1. Thin `map` into `temp` with the first table
// 2. Thin `temp` into `edges` with the second table
void thin_level(
    sycl::queue& queue,
    const Plane<const Mark> map,
    const Plane<std::uint8_t> temp,
    const Plane<std::uint8_t> edges
) {
    const Label label("thin");
    const sycl::range<2> pixels(map.height, map.width);

    // Parallel for all pixels
    queue.parallel_for(pixels, [=](sycl::id<2> id) {
        const int y = id[0];
        const int x = id[1];
        temp[y, x] = thinned(map, Mark::strong, first_table, y, x);
    });

    // Parallel for all pixels
    queue.parallel_for(pixels, [=](sycl::id<2> id) {
        const int y = id[0];
        const int x = id[1];
        edges[y, x] =
            thinned(Plane<const std::uint8_t>(temp), std::uint8_t(255), second_table, y, x);
    });
}

} // namespace

void Thin::run(sycl::queue& queue, const Levels<Mark>& map) {
    for (std::size_t i = 0; i < map.count(); ++i) {
        const Plane<std::uint8_t> temp{scratch.data(), map[i].width, map[i].height};
        thin_level(queue, map[i], temp, edges[i]);
    }
}

} // namespace portable
} // namespace cctag
