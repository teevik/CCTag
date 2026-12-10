/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CCTAG_PORTABLE_LABEL_HPP
#define CCTAG_PORTABLE_LABEL_HPP

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define CCTAG_PORTABLE_NVTX
#endif

namespace cctag {
namespace portable {

/// Names the time it is alive for profilers that read NVTX, like Nsight Systems, which also puts
/// the name on the kernels launched in that time. Does nothing when built without NVTX
struct Label {
    explicit Label([[maybe_unused]] const char* name) {
#ifdef CCTAG_PORTABLE_NVTX
        nvtxRangePushA(name);
#endif
    }
    ~Label() {
#ifdef CCTAG_PORTABLE_NVTX
        nvtxRangePop();
#endif
    }
    Label(const Label&) = delete;
    Label& operator=(const Label&) = delete;
};

} // namespace portable
} // namespace cctag

#endif
