/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 5 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 44
// ("Running rocalFogFixed", legacy fog_value=0.1, gray_value=0.3). rppt_fog takes no seed --
// deterministic, same reasoning as SnowFixed. node_fog.cpp's FogNode::init(intensity_param,
// gray_param) maps rocalFogFixed's (fog_value, gray_value) 1:1 straight through to
// rppt_fog's own (intensityFactor, greyFactor) order -- no reordering anywhere in this one.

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

constexpr float kFogValue = 0.1f, kGrayValue = 0.3f;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class FogFixedTest : public SkipListTest<Param> {};

TEST_P(FogFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalFogFixed(ctx, input, kFogValue, kGrayValue, /*is_output=*/true);
    });

    PinnedArray intensityStorage(decoded.n * sizeof(float));
    PinnedArray greyStorage(decoded.n * sizeof(float));
    auto* intensity = reinterpret_cast<float*>(intensityStorage.data());
    auto* grey = reinterpret_cast<float*>(greyStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        intensity[i] = kFogValue;
        grey[i] = kGrayValue;
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_fog(srcPtr, srcDesc, dstPtr, dstDesc, intensity, grey, roi,
                                    roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, FogFixedTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
