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

// Downsamples by averaging every 2x2 block
void downsample(
    sycl::queue& queue,
    const Plane<const std::uint8_t> src,
    const Plane<std::uint8_t> dest
) {
    const Label label("pyramid");

    queue.parallel_for(sycl::range<2>(dest.height, dest.width), [=](sycl::id<2> id) {
        const int y = id[0];
        const int x = id[1];

        // Sum 2x2 block
        const int corner_y = 2 * y;
        const int corner_x = 2 * x;
        const std::uint32_t sum = src[corner_y, corner_x]
            + src[corner_y, corner_x + 1]
            + src[corner_y + 1, corner_x]
            + src[corner_y + 1, corner_x + 1];

        // Divide, round to nearest and store
        dest[y, x] = static_cast<std::uint8_t>((sum + 2) / 4);
    });
}

} // namespace

void Pyramid::upload(sycl::queue& queue, const std::uint8_t* image) {
    queue.memcpy(sources[0].data, image, sources[0].size());
}

void Pyramid::run(sycl::queue& queue) {
    for (std::size_t level = 1; level < sources.count(); ++level) {
        downsample(queue, sources[level - 1], sources[level]);
    }
}

} // namespace portable
} // namespace cctag
