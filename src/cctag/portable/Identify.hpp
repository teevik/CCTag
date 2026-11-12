/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CCTAG_PORTABLE_IDENTIFY_HPP
#define CCTAG_PORTABLE_IDENTIFY_HPP

#include <cctag/CCTag.hpp>
#include <cctag/CCTagMarkersBank.hpp>
#include <cctag/Params.hpp>
#include <cctag/portable/Pipeline.hpp>

#include <opencv2/core.hpp>

namespace cctag {
namespace portable {

/// Identifies every candidate marker on the level 0 image and sets its status. The `device`
/// variant of the center search runs on the pipeline's device
void identify(
    Pipeline& pipeline,
    CCTag::List& markers,
    const cv::Mat& src,
    const CCTagMarkersBank& bank,
    const Parameters& params
);

} // namespace portable
} // namespace cctag

#endif
