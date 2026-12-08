/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalFog. FogNode declares
// exactly two ParameterVX<float> members, in this order (node_fog.h/.cpp):
//
//   FogNode::FogNode(...) : Node(...), _intensity_param(INTENSITY_VALUE_RANGE[0],
//   INTENSITY_VALUE_RANGE[1]), _gray_param(GRAY_VALUE_RANGE[0], GRAY_VALUE_RANGE[1]) {}
//   constexpr static float INTENSITY_VALUE_RANGE[2] = {0.1, 0.5};
//   constexpr static float GRAY_VALUE_RANGE[2] = {0.2, 0.8};
//
// -- sub-seed index 0 (intensity), index 1 (gray). node_fog.cpp's FogNode::init() maps rocalFog's
// (intensity_value, gray_value) 1:1 straight through to rppt_fog's (intensityFactor, greyFactor)
// order, same as fog_fixed_test.cpp documents.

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

// Copied from node_fog.h's private INTENSITY_VALUE_RANGE/GRAY_VALUE_RANGE (see file comment
// above).
constexpr float kIntensityRangeStart = 0.1f, kIntensityRangeEnd = 0.5f;
constexpr float kGrayRangeStart = 0.2f, kGrayRangeEnd = 0.8f;

class FogTest : public SkipListTest<TestConfig> {};

TEST_P(FogTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalFog(ctx, input, /*is_output=*/true, /*intensity_value=*/nullptr,
                /*gray_value=*/nullptr);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> intensities = ReplicateUniformDrawArray<float>(
        kIntensityRangeStart, kIntensityRangeEnd, seq.next(), decoded.n);
    const std::vector<float> grays =
        ReplicateUniformDrawArray<float>(kGrayRangeStart, kGrayRangeEnd, seq.next(), decoded.n);

    PinnedArray intensityStorage(decoded.n * sizeof(float));
    PinnedArray greyStorage(decoded.n * sizeof(float));
    auto* intensity = reinterpret_cast<float*>(intensityStorage.data());
    auto* grey = reinterpret_cast<float*>(greyStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        intensity[i] = intensities[i];
        grey[i] = grays[i];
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

INSTANTIATE_TEST_SUITE_P(Image_Effects, FogTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
