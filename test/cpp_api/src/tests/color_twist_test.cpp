/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalColorTwist. RGB-only,
// same reason color_twist_fixed_test.cpp is. ColorTwistNode declares four ParameterVX<float>
// members, in this order (node_color_twist.h/.cpp):
//
//   ColorTwistNode::ColorTwistNode(...) : Node(...), _alpha(ALPHA_RANGE[0], ALPHA_RANGE[1]),
//   _beta(BETA_RANGE[0], BETA_RANGE[1]), _hue(HUE_RANGE[0], HUE_RANGE[1]),
//   _sat(SAT_RANGE[0], SAT_RANGE[1]) {}
//   constexpr static float ALPHA_RANGE[2] = {0.1, 1.95};
//   constexpr static float BETA_RANGE[2] = {0.1, 25.0};
//   constexpr static float HUE_RANGE[2] = {5.0, 170.0};
//   constexpr static float SAT_RANGE[2] = {0.1, 0.4};
//
// -- sub-seed index 0 (alpha), 1 (beta), 2 (hue), 3 (sat). No null-guard anywhere in
// ColorTwistNode::init(FloatParam*, ...) -- all four are genuinely randomized. Param order to
// the kernel confirmed by color_twist_fixed_test.cpp: alpha/beta map positionally onto
// rppt_color_twist's brightnessTensor/contrastTensor slots.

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

// Copied from node_color_twist.h's private *_RANGE constants (see file comment above).
constexpr float kAlphaRangeStart = 0.1f, kAlphaRangeEnd = 1.95f;
constexpr float kBetaRangeStart = 0.1f, kBetaRangeEnd = 25.f;
constexpr float kHueRangeStart = 5.f, kHueRangeEnd = 170.f;
constexpr float kSatRangeStart = 0.1f, kSatRangeEnd = 0.4f;

class ColorTwistTest : public SkipListTest<TestConfig> {};

TEST_P(ColorTwistTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorTwist(ctx, input, /*is_output=*/true, /*alpha=*/nullptr, /*beta=*/nullptr,
                        /*hue=*/nullptr, /*sat=*/nullptr);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> alphas =
        ReplicateUniformDrawArray<float>(kAlphaRangeStart, kAlphaRangeEnd, seq.next(), decoded.n);
    const std::vector<float> betas =
        ReplicateUniformDrawArray<float>(kBetaRangeStart, kBetaRangeEnd, seq.next(), decoded.n);
    const std::vector<float> hues =
        ReplicateUniformDrawArray<float>(kHueRangeStart, kHueRangeEnd, seq.next(), decoded.n);
    const std::vector<float> sats =
        ReplicateUniformDrawArray<float>(kSatRangeStart, kSatRangeEnd, seq.next(), decoded.n);

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    PinnedArray betaStorage(decoded.n * sizeof(float));
    PinnedArray hueStorage(decoded.n * sizeof(float));
    PinnedArray satStorage(decoded.n * sizeof(float));
    auto* alpha = reinterpret_cast<float*>(alphaStorage.data());
    auto* beta = reinterpret_cast<float*>(betaStorage.data());
    auto* hue = reinterpret_cast<float*>(hueStorage.data());
    auto* sat = reinterpret_cast<float*>(satStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        alpha[i] = alphas[i];
        beta[i] = betas[i];
        hue[i] = hues[i];
        sat[i] = sats[i];
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_color_twist(srcPtr, srcDesc, dstPtr, dstDesc, alpha, beta, hue, sat, roi,
                                    roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, ColorTwistTest,
                         ::testing::ValuesIn(make_configs({Color::RGB})), config_param_name);

}  // namespace
