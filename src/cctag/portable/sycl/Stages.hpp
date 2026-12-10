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
#include <cctag/portable/sycl/Levels.hpp>

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Every stage owns the device memory of its output, and takes its input as arguments. A stage is
// built for frames of one size, given as the shapes of the pyramid levels

namespace cctag {
namespace portable {

/// 01: The source image of every level
struct Pyramid {
    Levels<std::uint8_t> sources;

    Pyramid(sycl::queue& queue, std::span<const Shape> shapes) :
        sources(queue, shapes) {}

    /// Copies an image into level 0
    void upload(sycl::queue& queue, const std::uint8_t* image);

    /// Halves every level into the next by averaging every 2x2 block
    void run(sycl::queue& queue);
};

/// 02: The gradient of every level
struct Gradient {
    Levels<std::int16_t> dx;
    Levels<std::int16_t> dy;

    Gradient(sycl::queue& queue, std::span<const Shape> shapes) :
        dx(queue, shapes),
        dy(queue, shapes),
        first_pass(queue, shapes[0].size()) {}

    void run(sycl::queue& queue, const Levels<std::uint8_t>& sources);

  private:
    /// The image after the column filter, before the row filter. As large as level 0, so every
    /// level fits
    DeviceArray<float> first_pass;
};

/// 03: Canny non-maximum suppression and double thresholding
struct Suppress {
    Levels<Mark> map;
    /// The union-find forest of hysteresis: the frame index of the parent of every pixel. Suppress
    /// makes every weak and strong pixel its own root
    Levels<std::int32_t> parent;

    Suppress(sycl::queue& queue, std::span<const Shape> shapes) :
        map(queue, shapes),
        parent(queue, shapes) {}

    void
    run(sycl::queue& queue,
        const Levels<std::int16_t>& dx,
        const Levels<std::int16_t>& dy,
        float low,
        float high);
};

/// 04: Canny hysteresis on every level of the frame at once. Overwrites the map and the forest
void hysteresis(sycl::queue& queue, Levels<Mark>& map, Levels<std::int32_t>& parent);

/// The value of an edge pixel in `Thin::edges`. Every other pixel is 0
constexpr std::uint8_t thinned_edge = 255;

/// 05: Thins the edges of every level to lines one pixel wide
struct Thin {
    Levels<std::uint8_t> edges;

    Thin(sycl::queue& queue, std::span<const Shape> shapes) :
        edges(queue, shapes),
        first_pass(queue, shapes[0].size()) {}

    void run(sycl::queue& queue, const Levels<Mark>& map);

  private:
    /// The image between the two passes. As large as level 0, so every level fits
    DeviceArray<std::uint8_t> first_pass;
};

/// 06: Lists the edges of every level, and links each to the first edges against and along its
/// gradient
struct Descend {
    /// The list of edges of each level, in device memory
    std::vector<std::span<Edge>> edge_lists;

    Descend(sycl::queue& queue, std::span<const Shape> shapes);

    /// Links edges at most `distance` steps away. Waits for the device
    void
    run(sycl::queue& queue,
        const Levels<std::uint8_t>& edges,
        const Levels<std::int16_t>& dx,
        const Levels<std::int16_t>& dy,
        int distance);

  private:
    /// For every edge pixel, its number in the list of edges of its level
    Levels<std::int32_t> edge_numbers;
    /// How many edges a level has before each row, as an image one pixel wide
    Levels<std::int32_t> edges_before_row;
    /// How many edges a row has before each cell, as an image with a pixel per cell
    Levels<std::int32_t> edges_before_cell;
    /// The memory behind `edge_lists`, one level after another. Grows to the most edges a frame has
    /// had
    DeviceArray<Edge> all_edges;
};

/// 07: Every edge of a level follows its links across the crowns and votes for the edge it ends on
void vote(sycl::queue& queue, std::span<Edge> edge_list, int crowns, float ratio);

/// 08: Searches the imaged center of the candidates of a frame. Its memory grows to the most
/// candidates a frame has had
struct Center {
    /// What the search of each candidate needs. The caller uploads them
    DeviceArray<CenterSearch> searches;
    /// The grid of each candidate. The caller uploads the first grids and downloads the narrowed
    /// ones
    DeviceArray<Grid> grids;

    explicit Center(sycl::queue& queue) :
        searches(queue),
        grids(queue),
        costs(queue) {}

    /// Searches the first `candidate_count` candidates on `image`. Every grid has `side` points
    /// along a side, and `iterations` is the most iterations any candidate needs
    void
    run(sycl::queue& queue,
        Plane<const std::uint8_t> image,
        int candidate_count,
        int side,
        int iterations);

  private:
    /// The cost of every point of every grid
    DeviceArray<float> costs;
};

} // namespace portable
} // namespace cctag

#endif
