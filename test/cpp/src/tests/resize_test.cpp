/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 0
// ("Running rocalResize"). rocalResize's dest_width/dest_height are caller-chosen exact numbers
// (deterministic), so the existing CallRpp oracle applies unchanged.
//
// ROCAL_SCALING_MODE_STRETCH (rocalResize's default scaling_mode) is assumed to mean "resize
// every image to exactly dest_width x dest_height, ignoring aspect ratio" -- i.e. the same
// full-rectangle request rppt_resize's dstImgSizes describes with no extra padding/letterboxing.
// If that assumption is wrong, this test (not a guess written into the harness) is what will
// show it.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

struct ResizeParams {
    unsigned destW, destH;
    std::string name() const { return "to" + std::to_string(destW) + "x" + std::to_string(destH); }
};

using Param = WithParams<ResizeParams>;
class ResizeTest : public SkipListTest<Param> {};

TEST_P(ResizeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ResizeParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalResize(ctx, input, op.destW, op.destH, /*is_output=*/true, ROCAL_SCALING_MODE_STRETCH,
                   /*max_size=*/{}, /*resize_shorter=*/0, /*resize_longer=*/0,
                   ROCAL_LINEAR_INTERPOLATION, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray imgSizesStorage(decoded.n * sizeof(RpptImagePatch));
    auto* imgSizes = reinterpret_cast<RpptImagePatchPtr>(imgSizesStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        imgSizes[i].width = op.destW;
        imgSizes[i].height = op.destH;
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, op.destH, op.destW,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_resize(srcPtr, srcDesc, dstPtr, dstDesc, imgSizes, BILINEAR, roi,
                                       roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, ResizeTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<ResizeParams>{{72, 96}, {18, 24}, {48, 36}})),
    op_config_name<ResizeParams>);

}  // namespace
