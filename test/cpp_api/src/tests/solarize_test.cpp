/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalSolarize. SolarizeNode
// declares exactly one ParameterVX<float> member (node_solarize.h/.cpp):
//
//   SolarizeNode::SolarizeNode(...) : Node(...), _threshold(THRESHOLD_RANGE[0],
//   THRESHOLD_RANGE[1]) {}
//   constexpr static float THRESHOLD_RANGE[2] = {0.0, 1.0};
//
// -- this pipeline's only ParameterFactory consumer, sub-seed index 0. Threshold-compare-and-
// invert, no float accumulation on the kept path, so kExact applies (same as
// solarize_fixed_test.cpp).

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

// Copied from node_solarize.h's private THRESHOLD_RANGE (see file comment above).
constexpr float kThresholdRangeStart = 0.f, kThresholdRangeEnd = 1.f;

class SolarizeTest : public SkipListTest<TestConfig> {};

TEST_P(SolarizeTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalSolarize(ctx, input, /*is_output=*/true, /*threshold=*/nullptr, ROCAL_NONE,
                      ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> thresholds = ReplicateUniformDrawArray<float>(
        kThresholdRangeStart, kThresholdRangeEnd, seq.next(), decoded.n);

    PinnedArray thresholdStorage(decoded.n * sizeof(float));
    auto* threshold = reinterpret_cast<float*>(thresholdStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) threshold[i] = thresholds[i];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_solarize(srcPtr, srcDesc, dstPtr, dstDesc, threshold, roi,
                                         roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, SolarizeTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
