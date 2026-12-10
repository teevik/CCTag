/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/Label.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <limits>

namespace cctag {
namespace portable {

namespace {

/// Whether the gradients of a and b face each other, `-a.gradient().dot(b.gradient()) >= 0` in the
/// reference. Compares the two products instead of adding them, since the device could fuse the
/// sum and round it differently
bool facing(const Edge& a, const Edge& b) {
    return float(a.dx) * float(b.dx) <= -(float(a.dy) * float(b.dy));
}

/// The distance between a and b, as distancePoints2D in the reference. The square root is taken as
/// a double, since that of a float is not correctly rounded on every device
float distance(const Edge& a, const Edge& b) {
    const int x = b.x - a.x;
    const int y = b.y - a.y;
    return float(sycl::sqrt(double(x * x + y * y)));
}

/// The steps of a field line so far
struct FieldLine {
    float length = 0;
    float shortest = std::numeric_limits<float>::max();
    float longest = 0;

    // Takes the step from edge a to edge b, and returns whether the line goes on
    // Conditions:
    // - b exists
    // - The gradients of a and b face each other
    // - Every two steps so far are within `ratio` of each other, which holds when the shortest and
    //   the longest are
    bool take(const Edge* edges, int a, int b, float ratio) {
        if (b < 0 || !facing(edges[a], edges[b])) {
            return false;
        }

        const float step = distance(edges[a], edges[b]);
        length += step;
        shortest = sycl::fmin(shortest, step);
        longest = sycl::fmax(longest, step);
        return longest <= shortest * ratio;
    }
};

} // namespace

// Every edge follows its links across the crowns, alternating against and along the gradient, and
// votes for the edge it ends on, storing it in `winner` and the length of the way in `length`
// Copied from the walk of vote in Vote.cpp. The host counts the votes
void vote(sycl::queue& queue, std::span<Edge> list, int crowns, float ratio) {
    const Label label("vote");
    if (list.empty()) {
        return;
    }

    Edge* edges = list.data();

    // Parallel for all edges
    queue.parallel_for(sycl::range<1>(list.size()), [=](sycl::id<1> id) {
        const int i = id[0];
        FieldLine line;
        int winner = -1;

        int current = edges[i].before;
        if (line.take(edges, i, current, ratio)) {
            for (int crown = 1; crown < crowns; ++crown) {
                winner = -1;

                const int after = edges[current].after;
                if (!line.take(edges, current, after, ratio)) {
                    break;
                }
                current = after;

                const int before = edges[current].before;
                if (!line.take(edges, current, before, ratio)) {
                    break;
                }
                current = before;
                winner = current;
            }
        }

        edges[i].winner = winner;
        edges[i].length = line.length;
    });
}

} // namespace portable
} // namespace cctag
