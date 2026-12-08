/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 7
// ("Running rocalBlur"). rocalBlur(ctx, input, is_output) takes no scalar parameters at all --
// its kernel size (3) and border type (REPLICATE) are hardcoded inside MIVisionX's
// amd_rpp/source/tensor/Blur.cpp (confirmed by reading that file directly), not exposed anywhere
// in rocal_api_augmentation.h. Those two hardcoded constants are the oracle's parameters here.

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

struct BlurParams {
    std::string name() const { return ""; }
};

using Param = WithParams<BlurParams>;
class BlurTest : public SkipListTest<Param> {};

TEST_P(BlurTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalBlur(ctx, input, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    // Hardcoded by MIVisionX's amd_rpp/source/tensor/Blur.cpp (BlurLocalData::kernelSize = 3,
    // ::borderType = REPLICATE), not configurable through rocalBlur's own signature.
    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_box_filter(srcPtr, srcDesc, dstPtr, dstDesc, /*kernelSize=*/3,
                                           REPLICATE, roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Filter, BlurTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<BlurParams>{{}})),
    op_config_name<BlurParams>);

}  // namespace
