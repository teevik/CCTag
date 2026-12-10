/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/Label.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <numeric>
#include <vector>

namespace cctag {
namespace portable {

namespace {

/// Descend splits every row into cells of this many pixels, and counts and numbers the edges of
/// each cell in parallel
constexpr int cell_width = 64;

/// The cells a row of the given width has
constexpr std::uint32_t cells_per_row(std::uint32_t width) {
    return (width + cell_width - 1) / cell_width;
}

/// The shapes of images with one pixel per row of each level
std::vector<Shape> row_shapes(std::span<const Shape> shapes) {
    std::vector<Shape> rows;
    for (const Shape shape : shapes) {
        rows.push_back({1, shape.height});
    }
    return rows;
}

/// The shapes of images with one pixel per cell of each level
std::vector<Shape> cell_shapes(std::span<const Shape> shapes) {
    std::vector<Shape> cells;
    for (const Shape shape : shapes) {
        cells.push_back({cells_per_row(shape.width), shape.height});
    }
    return cells;
}

/// -1, 0 or 1 by the sign of value
int sign(float value) {
    return (value > 0) - (value < 0);
}

/// Calls `visit` with the column of every edge in a cell of row y, from left to right
template <typename Visit>
void for_each_edge_in_cell(const Plane<const std::uint8_t> edges, int y, int cell, Visit visit) {
    const int end = sycl::min((cell + 1) * cell_width, int(edges.width));
    for (int x = cell * cell_width; x < end; ++x) {
        if (edges[y, x] == thinned_edge) {
            visit(x);
        }
    }
}

// Counts the edges of a level: those before every cell in its row into `edges_before_cell`, and
// those in every row into `edges_in_row`
// Steps:
// 1. Count the edges in every cell
// 2. In every row, turn the counts of its cells into the edges before each
void count_edges(
    sycl::queue& queue,
    const Plane<const std::uint8_t> edges,
    const Plane<std::int32_t> edges_before_cell,
    const Plane<std::int32_t> edges_in_row
) {
    const Plane<std::int32_t> edges_in_cell = edges_before_cell;
    const int cell_count = edges_before_cell.width;
    const int row_count = edges_before_cell.height;

    // Parallel for all cells
    queue.parallel_for(sycl::range<2>(row_count, cell_count), [=](sycl::id<2> id) {
        const int y = id[0];
        const int cell = id[1];
        int count = 0;
        for_each_edge_in_cell(edges, y, cell, [&](int) { ++count; });
        edges_in_cell[y, cell] = count;
    });

    // Parallel for all rows
    queue.parallel_for(sycl::range<1>(row_count), [=](sycl::id<1> id) {
        const int y = id[0];
        int edges_before = 0;
        for (int cell = 0; cell < cell_count; ++cell) {
            const int count = edges_in_cell[y, cell];
            edges_before_cell[y, cell] = edges_before;
            edges_before += count;
        }
        edges_in_row[y] = edges_before;
    });
}

/// Turns the number of edges in every row into the number of edges before it in its level, level
/// after level. Returns how many edges each level has
std::vector<std::size_t>
count_edges_before_rows(std::span<std::int32_t> rows, const Levels<std::uint8_t>& edges) {
    std::vector<std::size_t> edge_counts;
    auto row = rows.begin();
    for (std::size_t level = 0; level < edges.count(); ++level) {
        std::int32_t edges_before = 0;
        for (std::uint32_t y = 0; y < edges[level].height; ++y, ++row) {
            const std::int32_t edges_in_row = *row;
            *row = edges_before;
            edges_before += edges_in_row;
        }
        edge_counts.push_back(edges_before);
    }
    return edge_counts;
}

// Numbers the edges of a level in scan order, storing the number of each in `edge_numbers` and the
// edges themselves in `edge_list`, without links
// The number of an edge is the edges before its row, plus those before its cell in the row, plus
// those before it in the cell
void number_edges(
    sycl::queue& queue,
    const Plane<const std::uint8_t> edges,
    const Plane<const std::int16_t> dx,
    const Plane<const std::int16_t> dy,
    const Plane<const std::int32_t> edges_before_cell,
    const Plane<const std::int32_t> edges_before_row,
    const Plane<std::int32_t> edge_numbers,
    std::span<Edge> edge_list
) {
    Edge* list = edge_list.data();

    // Parallel for all cells
    const sycl::range<2> cells(edges_before_cell.height, edges_before_cell.width);
    queue.parallel_for(cells, [=](sycl::id<2> id) {
        const int y = id[0];
        const int cell = id[1];
        int number = edges_before_row[y] + edges_before_cell[y, cell];
        for_each_edge_in_cell(edges, y, cell, [&](int x) {
            edge_numbers[y, x] = number;
            list[number] = Edge{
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

/// The number of the first edge on the line that leaves `from` along its gradient, or against it
/// when `direction` is -1. It is -1 if the line leaves `bounds` or takes more than `distance` steps
/// Copied from gradientDirectionDescent in Bresenham.cpp:
/// - The line steps one pixel along its major axis, and one along its minor axis whenever the error
///   passes half a pixel
/// - The pixel after the first step is never checked
/// - From the third step it also checks the pixel one step back on the major axis
/// - The walk stops at `bounds`, the size of level 0, since every level of the reference has an
///   edge collection of that size
/// - The reference recomputes the direction from the same gradient after the first step, which
///   changes nothing, so it is left out
int first_edge(
    const Plane<const std::uint8_t> edges,
    const Plane<const std::int32_t> edge_numbers,
    const sycl::range<2> bounds,
    const int distance,
    const Edge& from,
    const int direction
) {
    const float gx = direction * from.dx;
    const float gy = direction * from.dy;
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
    const auto inside_bounds = [&]() -> bool {
        return x >= 0 && y >= 0 && x < int(bounds[1]) && y < int(bounds[0]);
    };
    const auto is_edge = [&](int y, int x) -> bool {
        return x < int(edges.width) && y < int(edges.height) && edges[y, x] == thinned_edge;
    };

    step();
    step();
    if (!inside_bounds()) {
        return -1;
    }
    if (is_edge(y, x)) {
        return edge_numbers[y, x];
    }

    for (int steps_taken = 2; steps_taken <= distance; ++steps_taken) {
        step();
        if (!inside_bounds()) {
            return -1;
        }
        if (is_edge(y, x)) {
            return edge_numbers[y, x];
        }

        const int back_x = steep ? x : x - major_step;
        const int back_y = steep ? y - major_step : y;
        if (is_edge(back_y, back_x)) {
            return edge_numbers[back_y, back_x];
        }
    }
    return -1;
}

// Links every edge of `edge_list` to the first edges against and along its gradient
void link_edges(
    sycl::queue& queue,
    const Plane<const std::uint8_t> edges,
    const Plane<const std::int32_t> edge_numbers,
    std::span<Edge> edge_list,
    sycl::range<2> bounds,
    int distance
) {
    if (edge_list.empty()) {
        return;
    }

    Edge* list = edge_list.data();

    // Parallel for all edges
    queue.parallel_for(sycl::range<1>(edge_list.size()), [=](sycl::id<1> id) {
        Edge& edge = list[id[0]];
        edge.before = first_edge(edges, edge_numbers, bounds, distance, edge, -1);
        edge.after = first_edge(edges, edge_numbers, bounds, distance, edge, 1);
    });
}

} // namespace

Descend::Descend(sycl::queue& queue, std::span<const Shape> shapes) :
    edge_numbers(queue, shapes),
    edges_before_row(queue, row_shapes(shapes)),
    edges_before_cell(queue, cell_shapes(shapes)),
    all_edges(queue) {}

// Lists the edges of every level into `edge_lists`, and links each to the first edges against and
// along its gradient, at most `distance` steps away
// Steps:
// 1. Count the edges in every row
// 2. On the host, turn the counts into the edges before every row. The host has to know how many
//    edges there are anyway, to make room for them and to launch over them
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

    // Step 1: `edges_before_row` holds the edges in every row for now
    for (std::size_t level = 0; level < level_count; ++level) {
        count_edges(queue, edges[level], edges_before_cell[level], edges_before_row[level]);
    }

    // Step 2: the rows go to the host and back. Both copies wait, since they use `rows`
    std::vector<std::int32_t> rows(edges_before_row.size());
    const std::size_t rows_bytes = rows.size() * sizeof(std::int32_t);
    queue.memcpy(rows.data(), edges_before_row.data(), rows_bytes).wait();
    const std::vector<std::size_t> edge_counts = count_edges_before_rows(rows, edges);
    queue.memcpy(edges_before_row.data(), rows.data(), rows_bytes).wait();

    // Makes room for the edges, and gives every level its part of them
    all_edges.reserve(std::accumulate(edge_counts.begin(), edge_counts.end(), std::size_t(0)));
    edge_lists.clear();
    Edge* level_start = all_edges.data();
    for (const std::size_t edge_count : edge_counts) {
        edge_lists.emplace_back(level_start, edge_count);
        level_start += edge_count;
    }

    // Step 3 and 4
    const sycl::range<2> bounds(edges[0].height, edges[0].width);
    for (std::size_t level = 0; level < level_count; ++level) {
        number_edges(
            queue,
            edges[level],
            dx[level],
            dy[level],
            edges_before_cell[level],
            edges_before_row[level],
            edge_numbers[level],
            edge_lists[level]
        );
        link_edges(queue, edges[level], edge_numbers[level], edge_lists[level], bounds, distance);
    }
}

} // namespace portable
} // namespace cctag
