/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/CenterSearch.hpp>

namespace cctag {
namespace portable {

// Searches the imaged center of one candidate. Copied from refineConicFamilyGlob,
// imageCenterOptimizationGlob and getNearbyPoints. The kernel of sycl/08_Center.cpp is this loop
// with one work-item per grid point
// Steps, per iteration:
// - Lays a grid of `grid_size` x `grid_size` points around the center, in the conditioned frame,
//   and evaluates every point
// - Moves the center to the best point and halves the grid
CenterResult search_center(const CenterSearch& search, Image image) {
    CenterResult result = first_result(search);
    const int points = search.grid_size * search.grid_size;

    float size = search.neighbour_size;
    for (int iteration = 0; iteration < search.iterations; ++iteration) {
        Evaluation evaluations[max_grid_size * max_grid_size];
        for (int g = 0; g < points; ++g) {
            const Point point = grid_point(search, result.center, size, g);
            evaluations[g] = evaluate(search, image, point);
        }

        if (!move_to_best(result, evaluations, points)) {
            return result;
        }
        size /= float((search.grid_size - 1) / 2);
    }
    return result;
}

} // namespace portable
} // namespace cctag
