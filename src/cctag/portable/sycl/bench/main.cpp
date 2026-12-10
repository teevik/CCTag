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
using cctag::portable::Grid;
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
    // An empty operation on `on_queue` that runs after an event of the other queue
    const auto mark = [&](sycl::queue& on_queue, const sycl::event& after) {
        return on_queue.submit([&](sycl::handler& handler) {
            handler.depends_on(after);
            handler.AdaptiveCpp_enqueue_custom_operation(nothing);
        });
    };

    const auto shapes = cctag::portable::pyramid_shapes(image.cols, image.rows, level_count);
    cctag::portable::Pyramid pyramid(queue, shapes);
    cctag::portable::Gradient gradient(queue, shapes);
    cctag::portable::Suppress suppress(queue, shapes);
    cctag::portable::Thin thin(queue, shapes);
    cctag::portable::Descend descend(queue, shapes);
    cctag::portable::Center center(queue);
    const bool runs_after_thin = stage == Stage::descend || stage == Stage::vote;

    // The stages before the timed one, as run() does
    pyramid.upload(queue, image.data);
    pyramid.run(queue);

    if (stage == Stage::suppress
        || stage == Stage::hysteresis
        || stage == Stage::thin
        || runs_after_thin) {
        gradient.run(queue, pyramid.sources);
    }
    if (stage == Stage::thin || runs_after_thin) {
        suppress.run(queue, gradient.dx, gradient.dy, canny_low, canny_high);
        cctag::portable::hysteresis(queue, suppress.map, suppress.parent);
    }
    if (runs_after_thin) {
        thin.run(queue, suppress.map);
    }
    if (stage == Stage::vote) {
        descend.run(queue, thin.edges, gradient.dx, gradient.dy, descend_distance);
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
    center.searches.upload(searches);

    // The timed stage on every level, as run() does
    const auto run_stage = [&] {
        switch (stage) {
            case Stage::pyramid:
                pyramid.run(queue);
                break;
            case Stage::gradient:
                gradient.run(queue, pyramid.sources);
                break;
            case Stage::suppress:
            case Stage::hysteresis:
                suppress.run(queue, gradient.dx, gradient.dy, canny_low, canny_high);
                if (stage == Stage::hysteresis) {
                    cctag::portable::hysteresis(queue, suppress.map, suppress.parent);
                }
                break;
            case Stage::thin:
                thin.run(queue, suppress.map);
                break;
            case Stage::descend:
                descend.run(queue, thin.edges, gradient.dx, gradient.dy, descend_distance);
                break;
            case Stage::vote:
                for (const auto edge_list : descend.edge_lists) {
                    cctag::portable::vote(queue, edge_list, crowns, vote_ratio);
                }
                break;
            case Stage::center:
                // Every call starts from the first grids, as a frame does
                center.grids.upload(grids);
                center.run(queue, pyramid.sources[0], search_count, side, iterations);
                break;
        }
    };

    // Time per call. Device time is from the first launch starting to the last one finishing, so it
    // includes the gaps between launches
    std::vector<double> host_ns;
    std::vector<double> device_ns;
    for (std::size_t sample = 0; sample < warmup + samples; ++sample) {
        queue.wait();
        const auto start = std::chrono::steady_clock::now();

        auto begin = clock.AdaptiveCpp_enqueue_custom_operation(nothing);
        mark(queue, begin);
        for (std::size_t call = 0; call < batch; ++call) {
            run_stage();
        }
        auto end = mark(clock, queue.AdaptiveCpp_enqueue_custom_operation(nothing));
        end.wait();

        const std::chrono::duration<double, std::nano> elapsed =
            std::chrono::steady_clock::now() - start;
        const auto device_elapsed =
            end.get_profiling_info<sycl::info::event_profiling::command_start>()
            - begin.get_profiling_info<sycl::info::event_profiling::command_end>();

        if (sample >= warmup) {
            host_ns.push_back(elapsed.count() / batch);
            device_ns.push_back(double(device_elapsed) / batch);
        }
    }

    const auto median_and_min = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return std::pair{values[(values.size() + 1) / 2 - 1], values.front()};
    };
    const auto [median_ns, min_ns] = median_and_min(host_ns);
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

        for (std::size_t i = 0; i < host_ns.size(); ++i) {
            out
                << Json{{"type", "sample"}, {"sample", i}, {"ns", host_ns[i]}, {"device_ns", device_ns[i]}}
                       .dump()
                << "\n";
        }

        out
            << Json{{"type", "summary"}, {"median_ns", median_ns}, {"min_ns", min_ns}, {"device_median_ns", device_median_ns}, {"device_min_ns", device_min_ns}}
                   .dump()
            << "\n";
    }
}
