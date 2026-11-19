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

// Searches the imaged center of every candidate on level 0
// - The center of every candidate lives in `results` between the launches
// - `iterations` is the most any candidate takes. One that takes fewer, or has no readable grid,
//   sits the rest out
// - The work-groups only spread the grid points: a group per row runs well on both devices, while
//   a plain range puts every point of the frame in one or two blocks on the GPU
// Steps, per iteration:
// - Takes the cost of every grid point of every candidate into `costs`
// - Moves the center of every candidate to the best point of its grid, and halves the grid
void search_centers(
    sycl::queue& queue,
    const Level& level,
    const CenterSearch* searches,
    CenterResult* results,
    float* costs,
    int count,
    int grid_size,
    float neighbour_size,
    int iterations
) {
    const Label label("center");
    const Image image = {level.source, int(level.width), int(level.height), int(level.width)};
    const int points = grid_size * grid_size;

    // Starts with every candidate's center at its ellipse center
    // Parallel for all candidates
    queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
        results[id] = first_result(searches[id]);
    });

    float size = neighbour_size;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        // Step 1: the cost of every point in a grid `size` wide around each candidate's center
        // Parallel for all grid points of all candidates, one work-group per row of a grid
        const auto grids = sycl::nd_range<1>(count * points, grid_size);
        queue.parallel_for(grids, [=](sycl::nd_item<1> item) {
            const int point = item.get_global_id(0);
            const int candidate = point / points;
            const int g = point % points;

            const CenterSearch& search = searches[candidate];
            const CenterResult& result = results[candidate];

            // Skips a candidate whose grid is already fine enough, or that had no readable grid
            if (iteration < search.iterations && result.found) {
                costs[point] = cost(search, image, grid_point(search, result.center, size, g));
            }
        });

        // Finally moves each candidate's center to the point of its grid with the lowest cost
        // Parallel for all candidates
        queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            const CenterSearch& search = searches[id];
            if (iteration < search.iterations && results[id].found) {
                move_to_best(search, results[id], costs + id[0] * points, size);
            }
        });

        // The next grid is half as wide around the new center
        size /= float((grid_size - 1) / 2);
    }
}

} // namespace portable
} // namespace cctag
