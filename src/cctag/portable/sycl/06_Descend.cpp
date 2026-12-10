/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/Label.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <vector>

namespace cctag {
namespace portable {

namespace {

/// The pixels of a cell, which descend splits the rows into to list the edges
constexpr int cell_width = 64;

/// The cells a row of the given width has
constexpr std::uint32_t cells_per_row(std::uint32_t width) {
    return (width + cell_width - 1) / cell_width;
}

/// The shapes of the images with a pixel per row, and with a pixel per cell
std::vector<Shape> row_shapes(std::span<const Shape> shapes) {
    std::vector<Shape> rows;
    for (const Shape shape : shapes) {
        rows.push_back({1, shape.height});
    }
    return rows;
}
std::vector<Shape> cell_shapes(std::span<const Shape> shapes) {
    std::vector<Shape> cells;
    for (const Shape shape : shapes) {
        cells.push_back({cells_per_row(shape.width), shape.height});
    }
    return cells;
}

/// -1, 0 or 1 by the sign of v
int sign(float v) {
    return (v > 0) - (v < 0);
}

/// The pixels of cell c of row y that are edges. A cell is `cell_width` pixels of a row
template <typename F>
void for_edges_of_cell(const Plane<const std::uint8_t> edges, int y, int c, F f) {
    const int end = sycl::min((c + 1) * cell_width, int(edges.width));
    for (int x = c * cell_width; x < end; ++x) {
        if (edges[y, x] == 255) {
            f(x);
        }
    }
}

// Counts the edges of `edges` before every cell in its row into `cells`, and those in every row
// into `rows`
// Steps:
// 1. Count the edges in every cell
// 2. In every row, turn the counts of its cells into the edges before each
void count_edges(
    sycl::queue& queue,
    const Plane<const std::uint8_t> edges,
    const Plane<std::int32_t> cells,
    const Plane<std::int32_t> rows
) {
    // Parallel for all cells
    queue.parallel_for(sycl::range<2>(cells.height, cells.width), [=](sycl::id<2> id) {
        const int y = id[0];
        const int c = id[1];
        int count = 0;
        for_edges_of_cell(edges, y, c, [&](int) { ++count; });
        cells[y, c] = count;
    });

    // Parallel for all rows
    queue.parallel_for(sycl::range<1>(cells.height), [=](sycl::id<1> id) {
        const int y = id[0];
        int before = 0;
        for (int c = 0; c < int(cells.width); ++c) {
            const int count = cells[y, c];
            cells[y, c] = before;
            before += count;
        }
        rows[y] = before;
    });
}

// Numbers the edges of `edges` in scan order, storing the number of each in `numbers` and the
// edges in `list`
// Conditions:
// - `rows` holds the number of the first edge of every row
void number_edges(
    sycl::queue& queue,
    const Plane<const std::uint8_t> edges,
    const Plane<const std::int16_t> dx,
    const Plane<const std::int16_t> dy,
    const Plane<const std::int32_t> cells,
    const Plane<const std::int32_t> rows,
    const Plane<std::int32_t> numbers,
    std::span<Edge> list
) {
    Edge* out = list.data();

    // Parallel for all cells
    queue.parallel_for(sycl::range<2>(cells.height, cells.width), [=](sycl::id<2> id) {
        const int y = id[0];
        const int c = id[1];
        int number = rows[y] + cells[y, c];
        for_edges_of_cell(edges, y, c, [&](int x) {
            numbers[y, x] = number;
            out[number] = Edge{
                .x = std::int16_t(x),
                .y = std::int16_t(y),
                .dx = dx[y, x],
                .dy = dy[y, x],
                .before = -1,
                .after = -1,
                .winner = -1,
                .length = 0
            };
            ++number;
        });
    });
}

/// The number of the first edge on the line from `from` along its gradient times `dir`, or -1 if
/// the line leaves `bounds` or takes more than `distance` steps
/// Copied from gradientDirectionDescent in Bresenham.cpp:
/// - The line steps one pixel along its major axis, and along its minor axis when the error passes
///   half a pixel
/// - The first step is never checked
/// - From the third step it also checks the pixel one step back on the major axis
/// - The walk stops at `bounds`, the size of level 0, since every level of the reference has an
///   edge collection of that size
/// - The reference recomputes the direction from the same gradient after the first step, which
///   changes nothing, so it is left out
int first_edge(
    const Plane<const std::uint8_t> edges,
    const Plane<const std::int32_t> numbers,
    const sycl::range<2> bounds,
    const int distance,
    const Edge& from,
    const int dir
) {
    const float gx = dir * from.dx;
    const float gy = dir * from.dy;
    const bool steep = sycl::fabs(gy) > sycl::fabs(gx);

    int x = from.x;
    int y = from.y;
    int& major = steep ? y : x;
    int& minor = steep ? x : y;
    const float major_gradient = steep ? gy : gx;
    const float minor_gradient = steep ? gx : gy;

    const float slope = sycl::fabs(minor_gradient / major_gradient);
    const int major_step = sign(major_gradient);
    const int minor_step = sign(minor_gradient);
    float error = 0;

    const auto step = [&] {
        error += slope;
        major += major_step;
        if (error >= 0.5f) {
            minor += minor_step;
            error -= 1;
        }
    };
    const auto inside = [&]() -> bool {
        return x >= 0 && y >= 0 && x < int(bounds[1]) && y < int(bounds[0]);
    };
    const auto is_edge = [&](int y, int x) -> bool {
        return x < int(edges.width) && y < int(edges.height) && edges[y, x] == 255;
    };

    step();
    step();
    if (!inside()) {
        return -1;
    }
    if (is_edge(y, x)) {
        return numbers[y, x];
    }

    for (int n = 2; n <= distance; ++n) {
        step();
        if (!inside()) {
            return -1;
        }
        if (is_edge(y, x)) {
            return numbers[y, x];
        }

        const int back_x = steep ? x : x - major_step;
        const int back_y = steep ? y - major_step : y;
        if (is_edge(back_y, back_x)) {
            return numbers[back_y, back_x];
        }
    }
    return -1;
}

// Links every edge of `list` to the first edges against and along its gradient
void link_edges(
    sycl::queue& queue,
    const Plane<const std::uint8_t> edges,
    const Plane<const std::int32_t> numbers,
    std::span<Edge> list,
    sycl::range<2> bounds,
    int distance
) {
    if (list.empty()) {
        return;
    }

    Edge* out = list.data();

    // Parallel for all edges
    queue.parallel_for(sycl::range<1>(list.size()), [=](sycl::id<1> id) {
        Edge& edge = out[id[0]];
        edge.before = first_edge(edges, numbers, bounds, distance, edge, -1);
        edge.after = first_edge(edges, numbers, bounds, distance, edge, 1);
    });
}

} // namespace

Descend::Descend(sycl::queue& queue, std::span<const Shape> shapes) :
    numbers(queue, shapes),
    rows(queue, row_shapes(shapes)),
    cells(queue, cell_shapes(shapes)),
    edge_list(queue) {}

// Lists the edges of every level into `lists`, and links each to the first edges against and
// along its gradient, at most `distance` steps away
// Steps:
// 1. Count the edges in every row
// 2. On the host, turn the counts into the number of the first edge of every row. The host has to
//    know how many edges there are anyway, to make room for them and to launch over them
// 3. Number the edges in scan order, as edgesPointsFromCanny in Canny.cpp does, and list them
// 4. Link the edges
void Descend::run(
    sycl::queue& queue,
    const Levels<std::uint8_t>& edges,
    const Levels<std::int16_t>& dx,
    const Levels<std::int16_t>& dy,
    int distance
) {
    const Label label("descend");
    const std::size_t level_count = edges.count();

    // 1.
    for (std::size_t i = 0; i < level_count; ++i) {
        count_edges(queue, edges[i], cells[i], rows[i]);
    }

    // 2.
    std::vector<std::int32_t> firsts(rows.size());
    queue.memcpy(firsts.data(), rows.data(), firsts.size() * sizeof(std::int32_t)).wait();

    std::vector<std::size_t> counts;
    auto row = firsts.begin();
    for (std::size_t i = 0; i < level_count; ++i) {
        std::int32_t number = 0;
        for (std::uint32_t y = 0; y < edges[i].height; ++y, ++row) {
            const std::int32_t count = *row;
            *row = number;
            number += count;
        }
        counts.push_back(number);
    }
    // Waits, since the copy reads `firsts`
    queue.memcpy(rows.data(), firsts.data(), firsts.size() * sizeof(std::int32_t)).wait();

    std::size_t edge_count = 0;
    for (const std::size_t count : counts) {
        edge_count += count;
    }
    edge_list.reserve(edge_count);

    lists.clear();
    Edge* list = edge_list.data();
    for (const std::size_t count : counts) {
        lists.emplace_back(list, count);
        list += count;
    }

    // 3. and 4.
    const sycl::range<2> bounds(edges[0].height, edges[0].width);
    for (std::size_t i = 0; i < level_count; ++i) {
        number_edges(queue, edges[i], dx[i], dy[i], cells[i], rows[i], numbers[i], lists[i]);
        link_edges(queue, edges[i], numbers[i], lists[i], bounds, distance);
    }
}

} // namespace portable
} // namespace cctag
