/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #9 of 10: the plan's deliberate "proves the skip-list catches a real defect
// end-to-end" case (Sec 3.2's table). Ports the intent of unit_tests.cpp's case 78
// ("Running rocalRemap"). Phase 0's audit (TESTING.md) found rocAL's HIP Remap path disagrees
// with its own HOST path (and with RPP) on grayscale input; skip_list.hpp seeds exactly that
// pattern ("Image_Geometric/RemapTest.Correctness/HIP_U8toU8_PLN1_*"), so running this file
// with ROCAL_TEST_NO_SKIP_LIST=1 is the reproduction recipe for that defect, and the normal run
// (skip list enabled) is expected to report that one case SKIPPED, not PASSED.
//
// This test uses CallRpp's two building blocks (RppHandle, DeviceTensor/PinnedArray from
// backend_memory.hpp) directly rather than CallRpp itself: remap's row/col lookup tables are a
// third per-pixel buffer CallRpp's two-buffer (src/dst) shape does not have a slot for.
//
// Transform: shifts every column right by a constant (clamped at the right edge), with the row
// map left as identity -- simple enough to construct identically for rocAL and the RPP oracle,
// but non-trivial enough that a row/column (x/y) swap bug in either marshalling path would show
// up as a wrong answer rather than coincidentally still looking correct (identity would not).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <algorithm>
#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

struct RemapParams {
    unsigned shiftX;
    std::string name() const { return "shift" + std::to_string(shiftX); }
};

using Param = WithParams<RemapParams>;
class RemapTest : public SkipListTest<Param> {};

TEST_P(RemapTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const RemapParams op = GetParam().op;
    const unsigned channels = channels_of(cfg.color);

    const HostTensor decoded = DecodeFixture(cfg);

    // Same map replicated for every image in the batch -- rppt_remap's docs size the tables at
    // width*height*batchSize, so rocAL's own row_remap/col_remap vectors are built the same way
    // here on the assumption that rocAL forwards them to RPP unchanged.
    std::vector<float> rowRemap(std::size_t(decoded.n) * decoded.h * decoded.w);
    std::vector<float> colRemap(std::size_t(decoded.n) * decoded.h * decoded.w);
    for (unsigned i = 0; i < decoded.n; ++i)
        for (unsigned y = 0; y < decoded.h; ++y)
            for (unsigned x = 0; x < decoded.w; ++x) {
                const std::size_t idx = (std::size_t(i) * decoded.h + y) * decoded.w + x;
                rowRemap[idx] = static_cast<float>(y);
                colRemap[idx] = static_cast<float>(std::min(x + op.shiftX, decoded.w - 1));
            }

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalRemap(ctx, input, /*is_output=*/true, decoded.h, decoded.w, rowRemap, colRemap,
                   ROCAL_LINEAR_INTERPOLATION, ROCAL_NONE, ROCAL_UINT8);
    });

    // See tensor_setup.hpp's rpp_layout_for(): RPP's geometric kernels need the layout tag itself
    // to match the channel-count convention (NCHW for 1 channel), not merely correct strides.
    const RpptLayout layout = rpp_layout_for(channels);
    RpptDesc srcDesc(decoded.n, channels, decoded.h, decoded.w, RpptDataType::U8, layout);
    RpptDesc dstDesc(decoded.n, channels, decoded.h, decoded.w, RpptDataType::U8, layout);
    // Unlike src/dst, the table's own layout is documented explicitly as NHWC regardless of
    // channel count (rppt_remap's doc: "table tensor descriptor (Restrictions - ... layout =
    // NHWC, c = 1)"), so rpp_layout_for() is deliberately not applied here.
    RpptDesc tableDesc(decoded.n, 1, decoded.h, decoded.w, RpptDataType::F32, RpptLayout::NHWC);

    PinnedArray roiStorage(decoded.n * sizeof(RpptROI));
    auto* roi = reinterpret_cast<RpptROI*>(roiStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        roi[i].xywhROI.xy.x = 0;
        roi[i].xywhROI.xy.y = 0;
        roi[i].xywhROI.roiWidth = static_cast<int>(decoded.w);
        roi[i].xywhROI.roiHeight = static_cast<int>(decoded.h);
    }

    RppHandle handle(cfg.backend, decoded.n);
    std::vector<std::uint8_t> dstHost(decoded.elements());
    RppStatus status = RPP_ERROR;

#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
    if (cfg.backend == RPP_HIP_BACKEND) {
        DeviceTensor srcDev(decoded.elements()), dstDev(decoded.elements());
        DeviceTensor rowDev(rowRemap.size() * sizeof(float)), colDev(colRemap.size() * sizeof(float));
        srcDev.copy_from_host(decoded.data.data());
        rowDev.copy_from_host(rowRemap.data());
        colDev.copy_from_host(colRemap.data());
        status = rppt_remap(srcDev.data(), &srcDesc, dstDev.data(), &dstDesc,
                            static_cast<float*>(rowDev.data()), static_cast<float*>(colDev.data()),
                            &tableDesc, BILINEAR, roi, XYWH, handle.handle(), RPP_HIP_BACKEND);
        handle.synchronize();
        ASSERT_EQ(status, RPP_SUCCESS) << "CallRpp: rppt_remap failed on RPP_HIP_BACKEND";
        dstDev.copy_to_host(dstHost.data());
    } else
#endif
    {
        auto* srcPtr = const_cast<std::uint8_t*>(decoded.data.data());
        status = rppt_remap(srcPtr, &srcDesc, dstHost.data(), &dstDesc, rowRemap.data(),
                            colRemap.data(), &tableDesc, BILINEAR, roi, XYWH, handle.handle(),
                            RPP_HOST_BACKEND);
        ASSERT_EQ(status, RPP_SUCCESS) << "CallRpp: rppt_remap failed on RPP_HOST_BACKEND";
    }

    EXPECT_TENSOR_NEAR(actual.data.data(), dstHost.data(), actual.n, actual.h, actual.w, actual.c,
                       kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, RemapTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<RemapParams>{{2}})),
    op_config_name<RemapParams>);

}  // namespace
