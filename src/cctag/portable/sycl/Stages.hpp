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

// A stage owns the device memory of what it makes, and takes what it reads as arguments. It is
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
        scratch(queue, shapes[0].size()) {}

    void run(sycl::queue& queue, const Levels<std::uint8_t>& sources);

  private:
    /// The image between the two filters, the size of level 0
    DeviceArray<float> scratch;
};

/// 03: Canny non-maximum suppression and double thresholding
struct Suppress {
    Levels<Mark> map;
    /// The union-find forest of hysteresis, where every weak and strong pixel is its own root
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

/// 05: Thins the edges of every level to lines one pixel wide
struct Thin {
    /// 255 on the thinned edges, else 0
    Levels<std::uint8_t> edges;

    Thin(sycl::queue& queue, std::span<const Shape> shapes) :
        edges(queue, shapes),
        scratch(queue, shapes[0].size()) {}

    void run(sycl::queue& queue, const Levels<Mark>& map);

  private:
    /// The image between the two passes, the size of level 0
    DeviceArray<std::uint8_t> scratch;
};

/// 06: Lists the edges of every level, and links each to the first edges against and along its
/// gradient
struct Descend {
    /// The edges of each level, in device memory
    std::vector<std::span<Edge>> lists;

    Descend(sycl::queue& queue, std::span<const Shape> shapes);

    /// Links edges at most `distance` steps away. Waits for the device
    void
    run(sycl::queue& queue,
        const Levels<std::uint8_t>& edges,
        const Levels<std::int16_t>& dx,
        const Levels<std::int16_t>& dy,
        int distance);

  private:
    /// The number of each thinned edge in the level's list of edges
    Levels<std::int32_t> numbers;
    /// The number of the first edge of each row, an image one pixel wide
    Levels<std::int32_t> rows;
    /// The edges before each cell in its row, an image with a pixel per cell
    Levels<std::int32_t> cells;
    /// The edges of every level, one level after another. Grows to the most a frame has had
    DeviceArray<Edge> edge_list;
};

/// 07: Every edge of a level follows its links across the crowns and votes for the edge it ends on
void vote(sycl::queue& queue, std::span<Edge> edges, int crowns, float ratio);

/// 08: Searches the imaged center of the candidates of a frame. Its memory grows to the most
/// candidates a frame has had
struct Center {
    /// The inputs and the grids of the candidates, which the caller copies to and from the device
    DeviceArray<CenterSearch> searches;
    DeviceArray<Grid> grids;

    explicit Center(sycl::queue& queue) :
        searches(queue),
        grids(queue),
        costs(queue) {}

    /// Searches the first `count` candidates on `image`. The grids have `side` points a side, and
    /// `iterations` is the most a candidate takes
    void
    run(sycl::queue& queue, Plane<const std::uint8_t> image, int count, int side, int iterations);

  private:
    /// The cost of every point of every grid
    DeviceArray<float> costs;
};

} // namespace portable
} // namespace cctag

#endif
