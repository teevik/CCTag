/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/CenterSearch.hpp>
#include <cctag/portable/Pipeline.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cctag {
namespace portable {

/// Every stage that depends on the size of a frame, built for the shapes of its pyramid levels
struct Stages {
    std::vector<Shape> shapes;
    Pyramid pyramid;
    Gradient gradient;
    Suppress suppress;
    Thin thin;
    Descend descend;

    Stages(sycl::queue& queue, std::vector<Shape> level_shapes) :
        shapes(std::move(level_shapes)),
        pyramid(queue, shapes),
        gradient(queue, shapes),
        suppress(queue, shapes),
        thin(queue, shapes),
        descend(queue, shapes) {}
};

struct Pipeline {
    Pipeline() = default;
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    sycl::queue queue{sycl::property::queue::in_order{}};
    /// The stages with what they made of the last frame, kept while frames have the same size
    std::optional<Stages> stages;
    Center center{queue};
};

namespace {

/// Copies a plane of device memory into host memory, and waits
template <typename T>
void download(sycl::queue& queue, Plane<T> plane, T* host) {
    queue.memcpy(host, plane.data, plane.size() * sizeof(T)).wait();
}

} // namespace

Pipeline& pipeline(int pipe_id) {
    // Leaked since static destructor would run after main, where SYCL backend is already shut down
    static std::map<int, Pipeline>& pipelines = *new std::map<int, Pipeline>;
    static std::mutex mutex;

    const std::lock_guard<std::mutex> lock(mutex);
    const auto inserted = pipelines.try_emplace(pipe_id);
    Pipeline& pipeline = inserted.first->second;

    if (inserted.second) {
        std::cerr
            << "SYCL device: "
            << pipeline.queue.get_device().get_info<sycl::info::device::name>()
            << std::endl;
    }

    return pipeline;
}

void run(
    Pipeline& pipeline,
    const std::uint8_t* image,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t levels,
    float canny_thr_low,
    float canny_thr_high
) {
    auto& queue = pipeline.queue;
    auto shapes = pyramid_shapes(width, height, levels);
    if (!pipeline.stages || pipeline.stages->shapes != shapes) {
        pipeline.stages.emplace(queue, std::move(shapes));
    }

    const float low = canny_thr_low * 256;
    const float high = canny_thr_high * 256;

    Stages& stages = *pipeline.stages;
    stages.pyramid.upload(queue, image);
    stages.pyramid.run(queue);
    stages.gradient.run(queue, stages.pyramid.sources);
    stages.suppress.run(queue, stages.gradient.dx, stages.gradient.dy, low, high);
}

void hysteresis(Pipeline& pipeline) {
    Stages& stages = *pipeline.stages;
    hysteresis(pipeline.queue, stages.suppress.map, stages.suppress.parent);
}

void thin(Pipeline& pipeline) {
    Stages& stages = *pipeline.stages;
    stages.thin.run(pipeline.queue, stages.suppress.map);
}

void descend(Pipeline& pipeline, int distance) {
    Stages& stages = *pipeline.stages;
    stages.descend
        .run(pipeline.queue, stages.thin.edges, stages.gradient.dx, stages.gradient.dy, distance);
}

void vote(Pipeline& pipeline, int crowns, float ratio) {
    for (const auto edges : pipeline.stages->descend.lists) {
        vote(pipeline.queue, edges, crowns, ratio);
    }
}

void search_centers(
    Pipeline& pipeline,
    const CenterSearch* searches,
    Grid* grids,
    std::size_t count
) {
    if (count == 0) {
        return;
    }

    // The grids of a frame share their side, and the search runs as long as the longest one
    const int side = grids[0].side;
    int iterations = 0;
    for (std::size_t i = 0; i < count; ++i) {
        iterations = std::max(iterations, grids[i].remaining);
    }

    auto& queue = pipeline.queue;
    Center& center = pipeline.center;
    center.searches.upload({searches, count});
    center.grids.upload({grids, count});
    center.run(queue, pipeline.stages->pyramid.sources[0], count, side, iterations);
    center.grids.download({grids, count});
}

void download_source(Pipeline& pipeline, std::uint32_t level, std::uint8_t* dst) {
    download(pipeline.queue, pipeline.stages->pyramid.sources[level], dst);
}

void download_gradient(
    Pipeline& pipeline,
    std::uint32_t level,
    std::int16_t* dx,
    std::int16_t* dy
) {
    download(pipeline.queue, pipeline.stages->gradient.dx[level], dx);
    download(pipeline.queue, pipeline.stages->gradient.dy[level], dy);
}

void download_map(Pipeline& pipeline, std::uint32_t level, Mark* dst) {
    download(pipeline.queue, pipeline.stages->suppress.map[level], dst);
}

void download_edges(Pipeline& pipeline, std::uint32_t level, std::uint8_t* dst) {
    download(pipeline.queue, pipeline.stages->thin.edges[level], dst);
}

std::size_t edge_count(Pipeline& pipeline, std::uint32_t level) {
    return pipeline.stages->descend.lists[level].size();
}

void download_edge_list(Pipeline& pipeline, std::uint32_t level, Edge* dst) {
    const std::span<Edge> edges = pipeline.stages->descend.lists[level];
    pipeline.queue.memcpy(dst, edges.data(), edges.size_bytes()).wait();
}

} // namespace portable
} // namespace cctag
