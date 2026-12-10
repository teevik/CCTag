/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CCTAG_PORTABLE_PIPELINE_HPP
#define CCTAG_PORTABLE_PIPELINE_HPP

#include <cstddef>
#include <cstdint>

namespace cctag {
namespace portable {

/// A pixel of the edge map after suppress
enum class Mark : std::uint8_t {
    none = 0,
    weak = 1,
    strong = 2
};

/// A pixel of the thinned edges of a level. The edges of a level are numbered in scan order, and
/// the links and the vote of an edge are those numbers, or -1 for none
struct Edge {
    std::int16_t x;
    std::int16_t y;
    std::int16_t dx;
    std::int16_t dy;
    /// The first edges against and along its gradient
    std::int32_t before;
    std::int32_t after;
    /// The edge it votes for
    std::int32_t winner;
    /// The length of its field line to the winner
    float length;
};

/// The state of each pipeline, one per pipe id
struct Pipeline;

struct CenterSearch;
struct Grid;

/// The pipeline of a pipe id, created on first use
Pipeline& pipeline(int pipe_id);

/// Uploads an image, builds the pyramid and runs every stage on every level
void run(
    Pipeline& pipeline,
    const std::uint8_t* image,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t levels,
    float canny_thr_low,
    float canny_thr_high
);

/// Runs hysteresis on every level
void hysteresis(Pipeline& pipeline);

/// Thins the edges of every level
void thin(Pipeline& pipeline);

/// Lists the edges of every level, and links each to the first edges against and along its
/// gradient, at most `distance` steps away
void descend(Pipeline& pipeline, int distance);

/// Every edge follows its links across the crowns and votes for the edge it ends on. Each step of
/// the way can be at most `ratio` times longer than another
void vote(Pipeline& pipeline, int crowns, float ratio);

/// Searches the imaged center of `count` candidates on level 0, starting from their first grids.
/// Copies the searches and grids to the device and the grids back
void search_centers(
    Pipeline& pipeline,
    const CenterSearch* searches,
    Grid* grids,
    std::size_t count
);

/// Copies the source image of a level into host memory
void download_source(Pipeline& pipeline, std::uint32_t level, std::uint8_t* dst);

/// Copies the gradient of a level into host memory
void download_gradient(Pipeline& pipeline, std::uint32_t level, std::int16_t* dx, std::int16_t* dy);

/// Copies the edge map of a level into host memory
void download_map(Pipeline& pipeline, std::uint32_t level, Mark* dst);

/// Copies the thinned edges of a level into host memory
void download_edges(Pipeline& pipeline, std::uint32_t level, std::uint8_t* dst);

/// How many edges a level has, after descend
std::size_t edge_count(Pipeline& pipeline, std::uint32_t level);

/// Copies the list of edges of a level into host memory
void download_edge_list(Pipeline& pipeline, std::uint32_t level, Edge* dst);

} // namespace portable
} // namespace cctag

#endif
