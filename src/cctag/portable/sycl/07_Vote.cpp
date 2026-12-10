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
/// reference. Compares the two products instead of adding them, since a device may fuse the sum
/// into one operation that rounds differently
bool facing(const Edge& a, const Edge& b) {
    return float(a.dx) * float(b.dx) <= -(float(a.dy) * float(b.dy));
}

/// The distance between a and b, as distancePoints2D in the reference. Takes the square root of a
/// double, since that of a float is not correctly rounded on every device
float distance(const Edge& a, const Edge& b) {
    const int across = b.x - a.x;
    const int down = b.y - a.y;
    return float(sycl::sqrt(double(across * across + down * down)));
}

/// A field line: the way an edge walks from link to link across the crowns
struct FieldLine {
    float length = 0;
    float shortest_step = std::numeric_limits<float>::max();
    float longest_step = 0;

    // Extends the line with the step from edge `from` to edge `to`, and returns whether the line
    // goes on
    // Conditions:
    // - `to` exists
    // - The gradients of `from` and `to` face each other
    // - No step so far is more than `ratio` times longer than another, which holds when the
    //   longest is not more than `ratio` times the shortest
    bool extend(const Edge* edges, int from, int to, float ratio) {
        if (to < 0 || !facing(edges[from], edges[to])) {
            return false;
        }

        const float step = distance(edges[from], edges[to]);
        length += step;
        shortest_step = sycl::fmin(shortest_step, step);
        longest_step = sycl::fmax(longest_step, step);
        return longest_step <= shortest_step * ratio;
    }
};

} // namespace

// Every edge follows its links across the crowns, alternating against and along the gradient, and
// votes for the edge it ends on, storing it in `winner` and the length of the way in `length`
// Copied from the walk of vote in Vote.cpp. The host counts the votes
void vote(sycl::queue& queue, std::span<Edge> edge_list, int crowns, float ratio) {
    const Label label("vote");
    if (edge_list.empty()) {
        return;
    }

    Edge* edges = edge_list.data();

    // Parallel for all edges
    queue.parallel_for(sycl::range<1>(edge_list.size()), [=](sycl::id<1> id) {
        const int voter = id[0];
        FieldLine line;
        int winner = -1;

        int current = edges[voter].before;
        if (line.extend(edges, voter, current, ratio)) {
            for (int crown = 1; crown < crowns; ++crown) {
                // An edge only has a winner if its line crosses every crown
                winner = -1;

                const int after = edges[current].after;
                if (!line.extend(edges, current, after, ratio)) {
                    break;
                }
                current = after;

                const int before = edges[current].before;
                if (!line.extend(edges, current, before, ratio)) {
                    break;
                }
                current = before;
                winner = current;
            }
        }

        edges[voter].winner = winner;
        edges[voter].length = line.length;
    });
}

} // namespace portable
} // namespace cctag
