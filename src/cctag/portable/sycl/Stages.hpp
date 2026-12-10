/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CCTAG_PORTABLE_SYCL_STAGES_HPP
#define CCTAG_PORTABLE_SYCL_STAGES_HPP

#include <cctag/portable/CenterSearch.hpp>
#include <cctag/portable/Pipeline.hpp>

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace cctag {
namespace portable {

struct Frame;

/// A view of image with given width and height in contiguous buffer
template <typename T>
struct Plane {
    T* data;
    std::uint32_t width;
    std::uint32_t height;

    /// The same plane, read only
    operator Plane<const T>() const {
        return {data, width, height};
    }

    /// The pixel in row y, column x
    T& operator[](int y, int x) const {
        return data[std::size_t(y) * width + x];
    }

    /// The pixel at index i in scan order
    T& operator[](std::size_t i) const {
        return data[i];
    }

    /// The number of pixels
    std::size_t size() const {
        return std::size_t(width) * height;
    }
};

/// The pixels of a cell, which descend splits the rows into to list the edges
constexpr int cell_width = 64;

/// The cells a row of the given width has
constexpr std::uint32_t cells_per_row(std::uint32_t width) {
    return (width + cell_width - 1) / cell_width;
}

/// The images of one pyramid level
struct Level {
    std::uint32_t width;
    std::uint32_t height;
    std::uint8_t* source;
    std::int16_t* dx;
    std::int16_t* dy;
    /// Part of the map of the whole frame, which holds every level one after another
    Mark* map;
    /// Part of the union-find forest of the whole frame, used by hysteresis
    std::int32_t* parent;
    /// 255 on the thinned edges, else 0
    std::uint8_t* edges;
    /// The number of each thinned edge in the level's list of edges
    std::int32_t* numbers;
    /// The number of the first edge of each row
    std::int32_t* rows;
    /// The edges before each cell in its row. A cell is `cell_width` pixels of a row
    std::int32_t* cells;
    /// The frame index of the first pixel, its index in the map and forest of the whole frame
    std::uint32_t first;

    /// The number of pixels
    std::size_t size() const {
        return std::size_t(width) * height;
    }

    Plane<std::uint8_t> source_plane() const {
        return {source, width, height};
    }
    Plane<std::int16_t> dx_plane() const {
        return {dx, width, height};
    }
    Plane<std::int16_t> dy_plane() const {
        return {dy, width, height};
    }
    Plane<Mark> map_plane() const {
        return {map, width, height};
    }
    Plane<std::int32_t> parent_plane() const {
        return {parent, width, height};
    }
    Plane<std::uint8_t> edges_plane() const {
        return {edges, width, height};
    }
    Plane<std::int32_t> numbers_plane() const {
        return {numbers, width, height};
    }
    Plane<std::int32_t> cells_plane() const {
        return {cells, cells_per_row(width), height};
    }
};

/// 01: Halves an image by averaging every 2x2 block
void downsample(sycl::queue& queue, const Level& src, const Level& dst);

/// 02: Computes dx and dy of a level
void gradient(sycl::queue& queue, const Level& level, float* scratch);

/// 03: Canny non-maximum suppression and double thresholding
void suppress(sycl::queue& queue, const Level& level, float low, float high);

/// 04: Canny hysteresis on every level of the frame at once
void hysteresis(sycl::queue& queue, std::span<const Level> levels);

/// 05: Thins the edges of a level to lines one pixel wide
void thin(sycl::queue& queue, const Level& level, std::uint8_t* scratch);

/// 06: Lists the edges of every level into `frame.lists`, and links each to the first edges
/// against and along its gradient, at most `distance` steps away. Waits for the device
void descend(sycl::queue& queue, Frame& frame, int distance);

/// 07: Every edge of a level follows its links across the crowns and votes for the edge it ends on
void vote(sycl::queue& queue, std::span<Edge> edges, int crowns, float ratio);

/// 08: Searches the imaged center of `count` candidates on level 0, in device memory. `costs` has
/// room for every point of every grid, and `iterations` is the most a candidate takes
void search_centers(
    sycl::queue& queue,
    const Level& level,
    const CenterSearch* searches,
    Grid* grids,
    float* costs,
    int count,
    int side,
    int iterations
);

} // namespace portable
} // namespace cctag

#endif
