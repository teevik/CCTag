/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/CenterSearch.hpp>
#include <cctag/portable/Pipeline.hpp>
#include <cctag/portable/sycl/Frame.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace cctag {
namespace portable {

struct Pipeline {
    Pipeline() = default;
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    sycl::queue queue{sycl::property::queue::in_order{}};
    /// The images of the last frame, kept while frames have the same size
    std::optional<Frame> frame;
    /// The inputs, grids and grid costs of the center search, grown to the most candidates a frame
    /// has had
    DeviceArray<CenterSearch> searches{queue};
    DeviceArray<Grid> grids{queue};
    DeviceArray<float> costs{queue};
};

namespace {

/// Copies a plane of device memory into host memory
template <typename T>
void download(sycl::queue& queue, Plane<T> plane, T* host) {
    queue.memcpy(host, plane.data, plane.size() * sizeof(T));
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
    if (!pipeline.frame || !pipeline.frame->fits(width, height, levels)) {
        pipeline.frame.emplace(pipeline.queue, width, height, levels);
    }

    auto& queue = pipeline.queue;
    const auto& pyramid = pipeline.frame->levels;
    float* scratch = pipeline.frame->scratch.data();
    queue.memcpy(pyramid[0].source, image, pyramid[0].size());

    for (std::size_t i = 1; i < pyramid.size(); ++i) {
        downsample(queue, pyramid[i - 1], pyramid[i]);
    }

    const float low = canny_thr_low * 256;
    const float high = canny_thr_high * 256;

    for (const auto& level : pyramid) {
        gradient(queue, level, scratch);
        suppress(queue, level, low, high);
    }
}

void hysteresis(Pipeline& pipeline) {
    hysteresis(pipeline.queue, pipeline.frame->levels);
}

void thin(Pipeline& pipeline) {
    // The intermediate image of gradient is free by now
    auto* scratch = reinterpret_cast<std::uint8_t*>(pipeline.frame->scratch.data());
    for (const auto& level : pipeline.frame->levels) {
        thin(pipeline.queue, level, scratch);
    }
}

void descend(Pipeline& pipeline, int distance) {
    descend(pipeline.queue, *pipeline.frame, distance);
}

void vote(Pipeline& pipeline, int crowns, float ratio) {
    for (const auto edges : pipeline.frame->lists) {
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

    pipeline.searches.upload({searches, count});
    pipeline.grids.upload({grids, count});
    pipeline.costs.reserve(count * side * side);
    search_centers(
        pipeline.queue,
        pipeline.frame->levels[0],
        pipeline.searches.data(),
        pipeline.grids.data(),
        pipeline.costs.data(),
        count,
        side,
        iterations
    );
    pipeline.grids.download({grids, count});
}

void download_source(Pipeline& pipeline, std::uint32_t level, std::uint8_t* dst) {
    download(pipeline.queue, pipeline.frame->levels[level].source_plane(), dst);
    pipeline.queue.wait();
}

void download_gradient(
    Pipeline& pipeline,
    std::uint32_t level,
    std::int16_t* dx,
    std::int16_t* dy
) {
    const Level& src = pipeline.frame->levels[level];
    download(pipeline.queue, src.dx_plane(), dx);
    download(pipeline.queue, src.dy_plane(), dy);
    pipeline.queue.wait();
}

void download_map(Pipeline& pipeline, std::uint32_t level, Mark* dst) {
    download(pipeline.queue, pipeline.frame->levels[level].map_plane(), dst);
    pipeline.queue.wait();
}

void download_edges(Pipeline& pipeline, std::uint32_t level, std::uint8_t* dst) {
    download(pipeline.queue, pipeline.frame->levels[level].edges_plane(), dst);
    pipeline.queue.wait();
}

std::size_t edge_count(Pipeline& pipeline, std::uint32_t level) {
    return pipeline.frame->lists[level].size();
}

void download_edge_list(Pipeline& pipeline, std::uint32_t level, Edge* dst) {
    const std::span<Edge> edges = pipeline.frame->lists[level];
    pipeline.queue.memcpy(dst, edges.data(), edges.size_bytes()).wait();
}

} // namespace portable
} // namespace cctag
