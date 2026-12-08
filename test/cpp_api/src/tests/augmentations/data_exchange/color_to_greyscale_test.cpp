/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 105
// ("Running rocalColorToGreyscale", default subpixel_layout=0 i.e. RGBtype). RGB-input-only: case
// 105 is in unit_tests.cpp's own rgb==0 invalid-combination guard (lines 593-603) -- converting an
// already-1-channel image to greyscale is meaningless. 3-channel source, 1-channel destination:
// the first op in this slice whose dst channel count differs from src, so this test exercises
// CallRpp's new (Wave 2) dstChannels override.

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

struct ColorToGreyscaleParams {
    int subpixelLayout;  // 0 = RGBtype, 1 = BGRtype (rocal_api_augmentation.h's subpixel_layout,
                         // cast straight into RpptSubpixelLayout -- confirmed via
                         // node_color_to_greyscale.cpp's ColorToGreyscaleNode::init).
    std::string name() const { return "layout" + std::to_string(subpixelLayout); }
};

using Param = WithParams<ColorToGreyscaleParams>;
class ColorToGreyscaleTest : public SkipListTest<Param> {};

TEST_P(ColorToGreyscaleTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ColorToGreyscaleParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorToGreyscale(ctx, input, /*is_output=*/true, op.subpixelLayout, ROCAL_UINT8);
    });

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr /*roi*/, RpptRoiType /*roiType*/, RppBackend backend) {
            return rppt_color_to_greyscale(srcPtr, srcDesc, dstPtr, dstDesc,
                                           static_cast<RpptSubpixelLayout>(op.subpixelLayout),
                                           h.handle(), backend);
        },
        /*roiX=*/0, /*roiY=*/0, /*roiW=*/-1, /*roiH=*/-1, /*dstChannels=*/1);

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_DataExchange, ColorToGreyscaleTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB}),
                                    std::vector<ColorToGreyscaleParams>{{0}, {1}})),
    op_config_name<ColorToGreyscaleParams>);

}  // namespace
