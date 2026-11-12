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
// - One work-group per candidate, one work-item per grid point
// - The work-items run every iteration of the search, so the whole search is one launch
// Steps, per iteration:
// - Every work-item evaluates its grid point into local memory
// - Every work-item picks the same best point from local memory and moves its center there, so no
//   work-item has to tell the others where the center went
void search_centers(
    sycl::queue& queue,
    const Level& level,
    const CenterSearch* searches,
    CenterResult* results,
    int count,
    int grid_size
) {
    const Label label("center");
    const Image image = {level.source, int(level.width), int(level.height), int(level.width)};
    const int points = grid_size * grid_size;

    queue.submit([&](sycl::handler& handler) {
        // The evaluations of the current grid of the work-group
        const sycl::local_accessor<Evaluation> evaluations(points, handler);

        // Parallel for all grid points of all candidates
        const auto range = sycl::nd_range<1>(count * points, points);
        handler.parallel_for(range, [=](sycl::nd_item<1> item) {
            const CenterSearch& search = searches[item.get_group(0)];
            const int g = item.get_local_id(0);

            CenterResult result = first_result(search);
            float size = search.neighbour_size;
            for (int iteration = 0; iteration < search.iterations; ++iteration) {
                const Point point = grid_point(search, result.center, size, g);
                evaluations[g] = evaluate(search, image, point);
                sycl::group_barrier(item.get_group());

                const bool moved = move_to_best(result, &evaluations[0], points);
                // The next grid overwrites the evaluations, which others may still be reading
                sycl::group_barrier(item.get_group());

                if (!moved) {
                    break;
                }
                size /= float((search.grid_size - 1) / 2);
            }

            if (g == 0) {
                results[item.get_group(0)] = result;
            }
        });
    });
}

} // namespace portable
} // namespace cctag
