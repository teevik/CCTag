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
// - The grid of every candidate stays in `grids` between the launches
// - `iterations` is the most iterations any candidate needs. A candidate that needs fewer, or has
//   no readable grid, sits the rest out
// - The work-groups are only there to spread the grid points: a group per row of a grid runs well
//   on both devices, while a plain range puts every point of the frame in one or two blocks on the
//   GPU
// Steps, per iteration:
// 1. Store the cost of every point of every grid in `costs`
// 2. Narrow every grid around its point of lowest cost
void search(
    sycl::queue& queue,
    const Image image,
    const CenterSearch* searches,
    Grid* grids,
    float* costs,
    int candidate_count,
    int side,
    int iterations
) {
    const Label label("center");
    const int points_per_grid = side * side;

    for (int iteration = 0; iteration < iterations; ++iteration) {
        // Step 1
        // Parallel for all grid points of all candidates, one work-group per row of a grid
        const auto every_point = sycl::nd_range<1>(candidate_count * points_per_grid, side);
        queue.parallel_for(every_point, [=](sycl::nd_item<1> item) {
            const int cost_index = item.get_global_id(0);
            const int candidate = cost_index / points_per_grid;
            const int grid_point = cost_index % points_per_grid;

            const Grid& grid = grids[candidate];
            if (grid.searching()) {
                costs[cost_index] = cost(searches[candidate], image, grid.point(grid_point));
            }
        });

        // Step 2
        // Parallel for all candidates
        queue.parallel_for(sycl::range<1>(candidate_count), [=](sycl::id<1> id) {
            const int candidate = id[0];

            Grid& grid = grids[candidate];
            if (grid.searching()) {
                grid.narrow(costs + candidate * points_per_grid);
            }
        });
    }
}

} // namespace

void Center::run(
    sycl::queue& queue,
    const Plane<const std::uint8_t> source,
    int candidate_count,
    int side,
    int iterations
) {
    const Image image = {source.data, int(source.width), int(source.height), int(source.width)};
    costs.reserve(std::size_t(candidate_count) * side * side);
    search(
        queue,
        image,
        searches.data(),
        grids.data(),
        costs.data(),
        candidate_count,
        side,
        iterations
    );
}

} // namespace portable
} // namespace cctag
