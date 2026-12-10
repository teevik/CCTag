/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/portable/Label.hpp>
#include <cctag/portable/sycl/Stages.hpp>

namespace cctag {
namespace portable {

namespace {

// tan(22.5°) and tan(67.5°) are used to determine the gradient direction
constexpr float tan22_5 = 0.41421356f;
constexpr float tan67_5 = 2.41421356f;

/// The neighbours of a pixel along its gradient, at `i - step` and `i + step`
struct Direction {
    int step;
    bool diagonal;
};

// Runs canny edge suppression of a level based on `dx` and `dy`, storing the result in `map`
// Conditions:
// - `none` if:
//   - `magnitude <= low`
//   - Pixel is on the border
//   - Isn't a local maximum
// - `weak` if local maximum and `low < magnitude <= high`
// - `strong` if local maximum and `magnitude > high`
// Weak and strong pixels also become their own root in `parent`, which saves hysteresis a launch.
// `first_index` is the frame index of the first pixel of the level
void suppress_level(
    sycl::queue& queue,
    const Plane<const std::int16_t> dx,
    const Plane<const std::int16_t> dy,
    const Plane<Mark> map,
    const Plane<std::int32_t> parent,
    const int first_index,
    const float low,
    const float high
) {
    const Label label("suppress");
    const int width = map.width;
    const int height = map.height;

    const auto magnitude_at = [=](int i) -> int {
        const int gx = dx[i];
        const int gy = dy[i];
        return int(sycl::rint(sycl::sqrt(float(gx * gx + gy * gy))));
    };

    // The gradient direction at index i, rounded to the nearest of the four axes through it
    const auto direction_at = [=](int i) -> Direction {
        const int gx = dx[i];
        const int gy = dy[i];
        const float ax = sycl::fabs(float(gx));
        const float ay = sycl::fabs(float(gy));

        if (ay < tan22_5 * ax) {
            return {1, false};
        }
        if (ay > tan67_5 * ax) {
            return {width, false};
        }

        // y points down, so a gradient with gx and gy of the same sign points down and right
        const bool same_sign = (gx < 0) == (gy < 0);
        return {same_sign ? width + 1 : width - 1, true};
    };

    // Whether the pixel at index i is a local maximum along its gradient. A tie with the pixel
    // before suppresses it. A tie with the pixel after keeps it.
    const auto is_maximum = [=](int i, int magnitude) -> bool {
        const Direction direction = direction_at(i);
        const int magnitude_before = magnitude_at(i - direction.step);
        const int magnitude_after = magnitude_at(i + direction.step);

        return magnitude > magnitude_before
            && (direction.diagonal ? magnitude > magnitude_after : magnitude >= magnitude_after);
    };

    // Parallel for all pixels
    queue.parallel_for(sycl::range<2>(height, width), [=](sycl::id<2> id) {
        const int y = id[0];
        const int x = id[1];
        const int i = y * width + x;

        const bool is_border = x == 0 || y == 0 || x == width - 1 || y == height - 1;

        const int magnitude = magnitude_at(i);
        if (is_border || magnitude <= low || !is_maximum(i, magnitude)) {
            map[i] = Mark::none;
            return;
        }

        map[i] = magnitude > high ? Mark::strong : Mark::weak;
        parent[i] = first_index + i;
    });
}

} // namespace

void Suppress::run(
    sycl::queue& queue,
    const Levels<std::int16_t>& dx,
    const Levels<std::int16_t>& dy,
    float low,
    float high
) {
    for (std::size_t level = 0; level < dx.count(); ++level) {
        suppress_level(
            queue,
            dx[level],
            dy[level],
            map[level],
            parent[level],
            parent.first_index(level),
            low,
            high
        );
    }
}

} // namespace portable
} // namespace cctag
