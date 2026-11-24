/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
// Times one stage of the portable pipeline in isolation
#include <cctag/portable/CenterSearch.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using cctag::portable::CenterSearch;
using cctag::portable::Grid;
using cctag::portable::Level;
using cctag::portable::Mark;
using Json = nlohmann::ordered_json;

enum class Stage {
    pyramid,
    gradient,
    suppress,
    hysteresis,
    thin,
    center
};

const std::map<std::string, Stage> stage_names = {
    {"pyramid", Stage::pyramid},
    {"gradient", Stage::gradient},
    {"suppress", Stage::suppress},
    {"hysteresis", Stage::hysteresis},
    {"thin", Stage::thin},
    {"center", Stage::center},
};

constexpr float canny_low = 0.01f * 256;
constexpr float canny_high = 0.04f * 256;
constexpr std::uint32_t level_count = 4;
constexpr std::size_t warmup = 3;

} // namespace

int main(int argc, char** argv) {
    std::string stage_name = "pyramid";
    std::string image_path;
    std::size_t batch = 100;
    std::size_t samples = 20;
    std::string out_path;
    std::string searches_path;

    CLI::App app(
        "Times one stage of the portable SYCL pipeline on every level. Hysteresis overwrites its "
        "input, so its time includes suppress. ACPP_VISIBILITY_MASK=cuda|omp picks the device.",
        "cctag-portable-bench"
    );
    app.add_option("--stage", stage_name)->check(CLI::IsMember(stage_names))->capture_default_str();
    app.add_option("--image", image_path, "Image to load as gray")->required();
    app.add_option("--batch", batch, "Calls per timed batch")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--samples", samples, "Measured batches")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--out", out_path, "JSON Lines output");
    app.add_option(
        "--searches",
        searches_path,
        "The candidates of center: their CenterSearch structs and then their first Grid structs, "
        "as "
        "the detector writes them to the file CCTAG_PORTABLE_CENTER_DUMP names"
    );
    CLI11_PARSE(app, argc, argv);

    const Stage stage = stage_names.at(stage_name);

    const cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        std::cerr << "cannot read " << image_path << "\n";
        return 1;
    }

    sycl::queue queue{sycl::property::queue::in_order{}};
    const auto device = queue.get_device().get_info<sycl::info::device::name>();

    // Device time comes from empty operations before and after a batch. They are on their own
    // queue, since profiling on the stage queue slows down every launch
    sycl::queue clock{
        queue.get_context(),
        queue.get_device(),
        {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
    };
    const auto nothing = [](sycl::interop_handle&) {};
    // An empty operation that runs after an event of the other queue
    const auto mark = [&](sycl::queue& on, const sycl::event& after) {
        return on.submit([&](sycl::handler& handler) {
            handler.depends_on(after);
            handler.AdaptiveCpp_enqueue_custom_operation(nothing);
        });
    };

    // The maps and forests are one buffer each, as in Pipeline.cpp
    std::size_t frame_size = 0;
    for (std::uint32_t i = 0; i < level_count; ++i) {
        frame_size += std::size_t(image.cols >> i) * (image.rows >> i);
    }
    auto* maps = sycl::malloc_device<Mark>(frame_size, queue);
    auto* parents = sycl::malloc_device<std::int32_t>(frame_size, queue);

    std::vector<Level> levels;
    std::uint32_t width = image.cols;
    std::uint32_t height = image.rows;
    std::uint32_t first = 0;
    for (std::uint32_t i = 0; i < level_count; ++i, width /= 2, height /= 2) {
        const auto size = std::size_t(width) * height;
        levels.push_back(
            {width,
             height,
             sycl::malloc_device<std::uint8_t>(size, queue),
             sycl::malloc_device<std::int16_t>(size, queue),
             sycl::malloc_device<std::int16_t>(size, queue),
             maps + first,
             parents + first,
             sycl::malloc_device<std::uint8_t>(size, queue),
             first}
        );
        first += size;
    }
    auto* intermediate = sycl::malloc_device<float>(std::size_t(image.cols) * image.rows, queue);

    // The stages before the timed one, as run() does
    queue.memcpy(levels[0].source, image.data, std::size_t(image.cols) * image.rows);
    for (std::size_t i = 1; i < levels.size(); ++i) {
        cctag::portable::downsample(queue, levels[i - 1], levels[i]);
    }

    if (stage == Stage::suppress || stage == Stage::hysteresis || stage == Stage::thin) {
        for (const auto& level : levels) {
            cctag::portable::gradient(queue, level, intermediate);
        }
    }
    if (stage == Stage::thin) {
        for (const auto& level : levels) {
            cctag::portable::suppress(queue, level, canny_low, canny_high);
        }
        cctag::portable::hysteresis(queue, levels);
    }

    // The candidates of one frame, in device memory as Pipeline.cpp has them
    std::vector<CenterSearch> searches;
    std::vector<Grid> grids;
    if (stage == Stage::center) {
        constexpr std::size_t candidate_size = sizeof(CenterSearch) + sizeof(Grid);
        std::ifstream in(searches_path, std::ios::binary | std::ios::ate);
        if (in && in.tellg() % candidate_size == 0) {
            searches.resize(std::size_t(in.tellg()) / candidate_size);
            grids.resize(searches.size());
            in.seekg(0);
            in.read(
                reinterpret_cast<char*>(searches.data()),
                searches.size() * sizeof(CenterSearch)
            );
            in.read(reinterpret_cast<char*>(grids.data()), grids.size() * sizeof(Grid));
        }
        if (searches.empty()) {
            std::cerr << "no candidates in --searches " << searches_path << "\n";
            return 1;
        }
        // The file is raw structs, so one written before CenterSearch or Grid changed reads as
        // garbage
        for (std::size_t i = 0; i < searches.size(); ++i) {
            const auto& cuts = searches[i].cuts;
            const Grid& grid = grids[i];
            if (cuts.count < 0
                || cuts.count > cctag::portable::max_cuts
                || cuts.sample_count < 2
                || cuts.sample_count > cctag::portable::max_samples
                || grid.side != grids[0].side
                || grid.side < 3
                || grid.side > cctag::portable::max_grid_size
                || grid.remaining < 0
                || !grid.found) {
                std::cerr << "--searches " << searches_path << " is stale, write it again\n";
                return 1;
            }
        }
    }
    const int search_count = searches.size();
    const int side = grids.empty() ? 0 : grids[0].side;
    int iterations = 0;
    for (const Grid& grid : grids) {
        iterations = std::max(iterations, grid.remaining);
    }
    auto* device_searches = sycl::malloc_device<CenterSearch>(searches.size(), queue);
    auto* device_grids = sycl::malloc_device<Grid>(grids.size(), queue);
    auto* device_costs = sycl::malloc_device<float>(searches.size() * side * side, queue);
    queue.memcpy(device_searches, searches.data(), searches.size() * sizeof(CenterSearch));

    // The timed stage on every level, as run() does
    const auto call = [&] {
        switch (stage) {
            case Stage::pyramid:
                for (std::size_t i = 1; i < levels.size(); ++i) {
                    cctag::portable::downsample(queue, levels[i - 1], levels[i]);
                }
                break;
            case Stage::gradient:
                for (const auto& level : levels) {
                    cctag::portable::gradient(queue, level, intermediate);
                }
                break;
            case Stage::suppress:
            case Stage::hysteresis:
                for (const auto& level : levels) {
                    cctag::portable::suppress(queue, level, canny_low, canny_high);
                }
                if (stage == Stage::hysteresis) {
                    cctag::portable::hysteresis(queue, levels);
                }
                break;
            case Stage::thin:
                for (const auto& level : levels) {
                    cctag::portable::thin(
                        queue,
                        level,
                        reinterpret_cast<std::uint8_t*>(intermediate)
                    );
                }
                break;
            case Stage::center:
                // Every call starts from the first grids, as a frame does
                queue.memcpy(device_grids, grids.data(), grids.size() * sizeof(Grid));
                cctag::portable::search_centers(
                    queue,
                    levels[0],
                    device_searches,
                    device_grids,
                    device_costs,
                    search_count,
                    side,
                    iterations
                );
                break;
        }
    };

    // Time per call. Device time is from the first launch starting to the last one finishing, so it
    // includes the gaps between launches
    std::vector<double> ns;
    std::vector<double> device_ns;
    for (std::size_t sample = 0; sample < warmup + samples; ++sample) {
        queue.wait();
        const auto start = std::chrono::steady_clock::now();

        auto begin = clock.AdaptiveCpp_enqueue_custom_operation(nothing);
        mark(queue, begin);
        for (std::size_t k = 0; k < batch; ++k) {
            call();
        }
        auto end = mark(clock, queue.AdaptiveCpp_enqueue_custom_operation(nothing));
        end.wait();

        const std::chrono::duration<double, std::nano> elapsed =
            std::chrono::steady_clock::now() - start;
        const auto device_elapsed =
            end.get_profiling_info<sycl::info::event_profiling::command_start>()
            - begin.get_profiling_info<sycl::info::event_profiling::command_end>();

        if (sample >= warmup) {
            ns.push_back(elapsed.count() / batch);
            device_ns.push_back(double(device_elapsed) / batch);
        }
    }

    const auto median_and_min = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return std::pair{values[(values.size() + 1) / 2 - 1], values.front()};
    };
    const auto [median_ns, min_ns] = median_and_min(ns);
    const auto [device_median_ns, device_min_ns] = median_and_min(device_ns);

    const std::string candidates =
        stage == Stage::center ? ", " + std::to_string(search_count) + " candidates" : "";
    std::printf(
        "%s: median %.2f us, min %.2f us per call (device median %.2f us, min %.2f us), "
        "%zu x %zu calls on %s%s\n",
        stage_name.c_str(),
        median_ns * 1e-3,
        min_ns * 1e-3,
        device_median_ns * 1e-3,
        device_min_ns * 1e-3,
        samples,
        batch,
        device.c_str(),
        candidates.c_str()
    );

    if (!out_path.empty()) {
        std::ofstream out(out_path);

        out << Json{
                   {"type", "run"},
                   {"stage", stage_name},
                   {"image", image_path},
                   {"width", image.cols},
                   {"height", image.rows},
                   {"levels", level_count},
                   {"device", device},
                   {"batch", batch},
                   {"samples", samples},
                   {"warmup", warmup},
                   {"candidates", search_count}
               }.dump()
            << "\n";

        for (std::size_t i = 0; i < ns.size(); ++i) {
            out
                << Json{{"type", "sample"}, {"sample", i}, {"ns", ns[i]}, {"device_ns", device_ns[i]}}
                       .dump()
                << "\n";
        }

        out
            << Json{{"type", "summary"}, {"median_ns", median_ns}, {"min_ns", min_ns}, {"device_median_ns", device_median_ns}, {"device_min_ns", device_min_ns}}
                   .dump()
            << "\n";
    }
}
