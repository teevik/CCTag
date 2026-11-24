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
#include <vector>

namespace cctag {
namespace portable {

struct Pipeline {
    Pipeline() = default;
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    sycl::queue queue{sycl::property::queue::in_order{}};
    std::vector<Level> levels;
    /// Temporary image the size of level 0, can be reused between passes
    float* intermediate = nullptr;
    /// The edge maps of every level, one after another
    Mark* maps = nullptr;
    /// The union-find forests of every level, one after another
    std::int32_t* parents = nullptr;
    /// The inputs, grids and grid costs of the center search, room for `center_capacity`
    /// candidates
    CenterSearch* searches = nullptr;
    Grid* grids = nullptr;
    float* costs = nullptr;
    std::size_t center_capacity = 0;
};

namespace {

void release(Pipeline& pipeline) {
    pipeline.queue.wait();

    for (const auto& level : pipeline.levels) {
        sycl::free(level.source, pipeline.queue);
        sycl::free(level.dx, pipeline.queue);
        sycl::free(level.dy, pipeline.queue);
        sycl::free(level.edges, pipeline.queue);
    }
    pipeline.levels.clear();

    sycl::free(pipeline.intermediate, pipeline.queue);
    pipeline.intermediate = nullptr;
    sycl::free(pipeline.maps, pipeline.queue);
    pipeline.maps = nullptr;
    sycl::free(pipeline.parents, pipeline.queue);
    pipeline.parents = nullptr;
    sycl::free(pipeline.searches, pipeline.queue);
    pipeline.searches = nullptr;
    sycl::free(pipeline.grids, pipeline.queue);
    pipeline.grids = nullptr;
    sycl::free(pipeline.costs, pipeline.queue);
    pipeline.costs = nullptr;
    pipeline.center_capacity = 0;
}

void allocate(Pipeline& pipeline, std::uint32_t width, std::uint32_t height, std::uint32_t count) {
    const auto& levels = pipeline.levels;

    if (levels.size() == count
        && count > 0
        && levels[0].width == width
        && levels[0].height == height) {
        return;
    }

    release(pipeline);

    pipeline.intermediate = sycl::malloc_device<float>(std::size_t(width) * height, pipeline.queue);

    // Hysteresis runs on every level at once, so the maps and forests are one buffer each
    std::size_t frame_size = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        frame_size += std::size_t(width >> i) * (height >> i);
    }
    pipeline.maps = sycl::malloc_device<Mark>(frame_size, pipeline.queue);
    pipeline.parents = sycl::malloc_device<std::int32_t>(frame_size, pipeline.queue);

    std::uint32_t first = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto size = std::size_t(width) * height;

        pipeline.levels.push_back(
            Level{
                .width = width,
                .height = height,
                .source = sycl::malloc_device<std::uint8_t>(size, pipeline.queue),
                .dx = sycl::malloc_device<std::int16_t>(size, pipeline.queue),
                .dy = sycl::malloc_device<std::int16_t>(size, pipeline.queue),
                .map = pipeline.maps + first,
                .parent = pipeline.parents + first,
                .edges = sycl::malloc_device<std::uint8_t>(size, pipeline.queue),
                .first = first
            }
        );

        first += size;
        width /= 2;
        height /= 2;
    }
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
    allocate(pipeline, width, height, levels);

    auto& queue = pipeline.queue;
    const auto& pyramid = pipeline.levels;
    queue.memcpy(pyramid[0].source, image, pyramid[0].size());

    for (std::size_t i = 1; i < pyramid.size(); ++i) {
        downsample(queue, pyramid[i - 1], pyramid[i]);
    }

    const float low = canny_thr_low * 256;
    const float high = canny_thr_high * 256;

    for (const auto& level : pyramid) {
        gradient(queue, level, pipeline.intermediate);
        suppress(queue, level, low, high);
    }
}

void hysteresis(Pipeline& pipeline) {
    hysteresis(pipeline.queue, pipeline.levels);
}

void thin(Pipeline& pipeline) {
    // The intermediate image of gradient is free by now
    auto* scratch = reinterpret_cast<std::uint8_t*>(pipeline.intermediate);
    for (const auto& level : pipeline.levels) {
        thin(pipeline.queue, level, scratch);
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

    auto& queue = pipeline.queue;
    const int side = grids[0].side;

    // Grows with the most candidates a frame has had
    if (count > pipeline.center_capacity) {
        sycl::free(pipeline.searches, queue);
        sycl::free(pipeline.grids, queue);
        sycl::free(pipeline.costs, queue);
        pipeline.searches = sycl::malloc_device<CenterSearch>(count, queue);
        pipeline.grids = sycl::malloc_device<Grid>(count, queue);
        pipeline.costs = sycl::malloc_device<float>(count * side * side, queue);
        pipeline.center_capacity = count;
    }

    int iterations = 0;
    for (std::size_t i = 0; i < count; ++i) {
        iterations = std::max(iterations, grids[i].remaining);
    }

    queue.memcpy(pipeline.searches, searches, count * sizeof(CenterSearch));
    queue.memcpy(pipeline.grids, grids, count * sizeof(Grid));
    search_centers(
        queue,
        pipeline.levels[0],
        pipeline.searches,
        pipeline.grids,
        pipeline.costs,
        count,
        side,
        iterations
    );
    queue.memcpy(grids, pipeline.grids, count * sizeof(Grid)).wait();
}

void download_source(Pipeline& pipeline, std::uint32_t level, std::uint8_t* dst) {
    const Level& src = pipeline.levels[level];
    pipeline.queue.memcpy(dst, src.source, src.size()).wait();
}

void download_gradient(
    Pipeline& pipeline,
    std::uint32_t level,
    std::int16_t* dx,
    std::int16_t* dy
) {
    const Level& src = pipeline.levels[level];
    pipeline.queue.memcpy(dx, src.dx, src.size() * sizeof(std::int16_t));
    pipeline.queue.memcpy(dy, src.dy, src.size() * sizeof(std::int16_t));
    pipeline.queue.wait();
}

void download_map(Pipeline& pipeline, std::uint32_t level, Mark* dst) {
    const Level& src = pipeline.levels[level];
    pipeline.queue.memcpy(dst, src.map, src.size()).wait();
}

void download_edges(Pipeline& pipeline, std::uint32_t level, std::uint8_t* dst) {
    const Level& src = pipeline.levels[level];
    pipeline.queue.memcpy(dst, src.edges, src.size()).wait();
}

} // namespace portable
} // namespace cctag
