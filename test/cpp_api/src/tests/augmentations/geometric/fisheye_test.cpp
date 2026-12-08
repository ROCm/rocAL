/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 10
// ("Running rocalFishEye"). Takes no parameters at all on either the rocAL or RPP side
// (confirmed via rocal_api_augmentation.h and rppt_tensor_geometric_augmentations.h) -- the
// fisheye distortion itself is a fixed function of each image's own dimensions.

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

struct FishEyeParams {
    std::string name() const { return ""; }
};

using Param = WithParams<FishEyeParams>;
class FishEyeTest : public SkipListTest<Param> {};

TEST_P(FishEyeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalFishEye(ctx, input, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_fisheye(srcPtr, srcDesc, dstPtr, dstDesc, roi, roiType, h.handle(),
                                        backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, FishEyeTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<FishEyeParams>{{}})),
    op_config_name<FishEyeParams>);

}  // namespace
