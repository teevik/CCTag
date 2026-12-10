/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
// Times one stage of the portable pipeline in isolation
#include <cctag/portable/CenterSearch.hpp>
#include <cctag/portable/sycl/Frame.hpp>
#include <cctag/portable/sycl/Stages.hpp>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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
using cctag::portable::DeviceArray;
using cctag::portable::Grid;
using cctag::portable::Level;
using cctag::portable::Point;
using Json = nlohmann::ordered_json;

enum class Stage {
    pyramid,
    gradient,
    suppress,
    hysteresis,
    thin,
    descend,
    vote,
    center
};

const std::map<std::string, Stage> stage_names = {
    {"pyramid", Stage::pyramid},
    {"gradient", Stage::gradient},
    {"suppress", Stage::suppress},
    {"hysteresis", Stage::hysteresis},
    {"thin", Stage::thin},
    {"descend", Stage::descend},
    {"vote", Stage::vote},
    {"center", Stage::center},
};

constexpr float canny_low = 0.01f * 256;
constexpr float canny_high = 0.04f * 256;
constexpr std::uint32_t level_count = 4;
constexpr std::size_t warmup = 3;
/// The detector's defaults for distSearch, nCrowns and ratioVoting
constexpr int descend_distance = 30;
constexpr int crowns = 3;
constexpr float vote_ratio = 4;

/// The radius of the circles center searches, about the size of the markers of problem 01
constexpr float circle_radius = 60;

// The center search of a circle, prepared as the detector prepares a marker's, with the cut sizes
// of the detector's defaults
// - The canonical form of a circle is diag(1, 1, -r^2), so the canonical frame is the image shifted
//   to the circle's center
// - The cuts end evenly around the circle
CenterSearch circle_search(Point center, float radius) {
    CenterSearch search;
    search.ellipse.q11 = 1;
    search.ellipse.q22 = 1;
    search.ellipse.q33 = -radius * radius;
    search.ellipse.to_canonic = {{{1, 0, -center.x}, {0, 1, -center.y}, {0, 0, 1}}};
    search.ellipse.from_canonic = {{{1, 0, center.x}, {0, 1, center.y}, {0, 0, 1}}};

    search.cuts.signal_begin = 0.25f;
    search.cuts.sample_count = 100;
    search.cuts.count = 22;
    for (int i = 0; i < search.cuts.count; ++i) {
        const float angle = 2 * float(M_PI) * i / search.cuts.count;
        search.cuts.stops[i] = center + Point{std::cos(angle), std::sin(angle)} * radius;
    }
    return search;
}

} // namespace

int main(int argc, char** argv) {
    std::string stage_name = "pyramid";
    std::string image_path;
    std::size_t batch = 100;
    std::size_t samples = 20;
    std::string out_path;
    int candidate_count = 9;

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
           "--candidates",
           candidate_count,
           "Circles center searches, in rows across the image. The time of a search does not "
           "depend on the image, so they stand in for the detector's candidates"
    )
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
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

    cctag::portable::Frame frame(queue, image.cols, image.rows, level_count);
    const auto& levels = frame.levels;
    float* intermediate = frame.scratch.data();
    const bool after_thin = stage == Stage::descend || stage == Stage::vote;

    // The stages before the timed one, as run() does
    queue.memcpy(levels[0].source, image.data, std::size_t(image.cols) * image.rows);
    for (std::size_t i = 1; i < levels.size(); ++i) {
        cctag::portable::downsample(queue, levels[i - 1], levels[i]);
    }

    if (stage == Stage::suppress
        || stage == Stage::hysteresis
        || stage == Stage::thin
        || after_thin) {
        for (const auto& level : levels) {
            cctag::portable::gradient(queue, level, intermediate);
        }
    }
    if (stage == Stage::thin || after_thin) {
        for (const auto& level : levels) {
            cctag::portable::suppress(queue, level, canny_low, canny_high);
        }
        cctag::portable::hysteresis(queue, levels);
    }
    if (after_thin) {
        for (const auto& level : levels) {
            cctag::portable::thin(queue, level, reinterpret_cast<std::uint8_t*>(intermediate));
        }
    }
    if (stage == Stage::vote) {
        cctag::portable::descend(queue, frame, descend_distance);
    }

    // The candidates of center, circles every 2.5 radii
    std::vector<CenterSearch> searches;
    std::vector<Grid> grids;
    const float spacing = 2.5f * circle_radius;
    const int columns = int((image.cols - 2 * spacing) / spacing) + 1;
    for (int i = 0; i < candidate_count; ++i) {
        const Point center =
            Point{float(i % columns), float(i / columns)} * spacing + Point{spacing, spacing};
        searches.push_back(circle_search(center, circle_radius));
        grids.push_back(cctag::portable::first_grid(center, circle_radius, 0.2f, 5));
    }
    const int search_count = searches.size();
    const int side = grids.empty() ? 0 : grids[0].side;
    int iterations = 0;
    for (const Grid& grid : grids) {
        iterations = std::max(iterations, grid.remaining);
    }
    DeviceArray<CenterSearch> device_searches(queue);
    DeviceArray<Grid> device_grids(queue, grids.size());
    DeviceArray<float> device_costs(queue, searches.size() * side * side);
    device_searches.upload(searches);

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
            case Stage::descend:
                cctag::portable::descend(queue, frame, descend_distance);
                break;
            case Stage::vote:
                for (const auto edges : frame.lists) {
                    cctag::portable::vote(queue, edges, crowns, vote_ratio);
                }
                break;
            case Stage::center:
                // Every call starts from the first grids, as a frame does
                device_grids.upload(grids);
                cctag::portable::search_centers(
                    queue,
                    levels[0],
                    device_searches.data(),
                    device_grids.data(),
                    device_costs.data(),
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
