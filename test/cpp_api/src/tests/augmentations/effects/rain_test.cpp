/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalRain.
// rocalRain's rain_percentage/rain_width/rain_height/rain_slant_angle are plain scalar
// arguments (not ParameterVX-backed) in both the Fixed and non-Fixed API -- they stay literal
// constants here, identical to rain_fixed_test.cpp's values -- only `rain_transparency` is
// randomized via ParameterFactory. RainNode declares exactly one ParameterVX<float> member
// (node_rain.h/.cpp):
//
//   RainNode::RainNode(...) : Node(...), _rain_transparency(RAIN_TRANSPARENCY_RANGE[0],
//   RAIN_TRANSPARENCY_RANGE[1]) {}
//   constexpr static float RAIN_TRANSPARENCY_RANGE[2] = {0.2, 0.3};
//
// -- this pipeline's only ParameterFactory consumer, sub-seed index 0.
//
// Known, documented risk carried forward from rain_fixed_test.cpp (unresolved, not introduced
// by this test): rppt_rain places raindrops using RNG state inside the RppHandle, with no
// explicit seed exposed by either rocalRain or rppt_rain -- if that RNG state isn't
// deterministically re-initialized identically by every rppCreate()/rocalCreate() call, actual
// and expected could diverge on drop placement alone. Same wider tolerance as
// rain_fixed_test.cpp for the same reason.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/seeded_random.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

// Copied from node_rain.h's private RAIN_TRANSPARENCY_RANGE (see file comment above).
constexpr float kTransparencyRangeStart = 0.2f, kTransparencyRangeEnd = 0.3f;
// Same literal percentage/width/height/slant_angle as rain_fixed_test.cpp.
constexpr float kRainPercentage = 0.1f;
constexpr int kRainWidth = 2, kRainHeight = 8;
constexpr float kRainSlantAngle = 30.f;

class RainTest : public SkipListTest<TestConfig> {};

TEST_P(RainTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalRain(ctx, input, /*is_output=*/true, kRainPercentage, kRainWidth, kRainHeight,
                 kRainSlantAngle, /*rain_transparency=*/nullptr, ROCAL_NONE, ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> transparencies = ReplicateUniformDrawArray<float>(
        kTransparencyRangeStart, kTransparencyRangeEnd, seq.next(), decoded.n);

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    auto* alpha = reinterpret_cast<float*>(alphaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) alpha[i] = transparencies[i];

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_rain(srcPtr, srcDesc, dstPtr, dstDesc, kRainPercentage,
                             static_cast<Rpp32u>(kRainWidth), static_cast<Rpp32u>(kRainHeight),
                             kRainSlantAngle, alpha, roi, roiType, h.handle(), backend);
        });

    // See file comment: unconfirmed RNG-seeding risk, wider tolerance than kExact/
    // kRoundingTolerance, same as rain_fixed_test.cpp.
    constexpr Tolerance kRainTolerance{2.0, 0.01};
    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRainTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, RainTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
