/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/CenterSearch.hpp>
#include <cctag/portable/Label.hpp>
#include <cctag/portable/sycl/Stages.hpp>

namespace cctag {
namespace portable {

namespace {

// Searches the imaged center of every candidate
// - The grid of every candidate lives in `grids` between the launches
// - `iterations` is the most any candidate takes. One that takes fewer, or has no readable grid,
//   sits the rest out
// - The work-groups only spread the grid points: a group per row runs well on both devices, while
//   a plain range puts every point of the frame in one or two blocks on the GPU
// Steps, per iteration:
// - Takes the cost of every point of every grid into `costs`
// - Narrows every grid around its point of lowest cost
void search(
    sycl::queue& queue,
    const Image image,
    const CenterSearch* searches,
    Grid* grids,
    float* costs,
    int count,
    int side,
    int iterations
) {
    const Label label("center");
    const int points = side * side;

    for (int iteration = 0; iteration < iterations; ++iteration) {
        // Step 1: the cost of every point of every grid
        // Parallel for all grid points of all candidates, one work-group per row of a grid
        const auto every_point = sycl::nd_range<1>(count * points, side);
        queue.parallel_for(every_point, [=](sycl::nd_item<1> item) {
            const int point = item.get_global_id(0);
            const int candidate = point / points;
            const int g = point % points;

            const Grid& grid = grids[candidate];
            if (grid.searching()) {
                costs[point] = cost(searches[candidate], image, grid.point(g));
            }
        });

        // Step 2: every grid narrows around its best point
        // Parallel for all candidates
        queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            Grid& grid = grids[id];
            if (grid.searching()) {
                grid.narrow(costs + id[0] * points);
            }
        });
    }
}

} // namespace

void Center::run(
    sycl::queue& queue,
    const Plane<const std::uint8_t> source,
    int count,
    int side,
    int iterations
) {
    const Image image = {source.data, int(source.width), int(source.height), int(source.width)};
    costs.reserve(std::size_t(count) * side * side);
    search(queue, image, searches.data(), grids.data(), costs.data(), count, side, iterations);
}

} // namespace portable
} // namespace cctag
