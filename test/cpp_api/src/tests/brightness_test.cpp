/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalBrightness.
// BrightnessNode declares three ParameterVX members, in this order (node_brightness.h/.cpp):
//
//   BrightnessNode::BrightnessNode(...) : Node(...), _alpha(ALPHA_RANGE[0], ALPHA_RANGE[1]),
//   _beta(BETA_RANGE[0], BETA_RANGE[1]),
//   _conditional_execution(CONDITIONAL_EXECUTION_RANGE[0], CONDITIONAL_EXECUTION_RANGE[1]) {}
//   constexpr static float ALPHA_RANGE[2] = {0.1, 1.95};
//   constexpr static float BETA_RANGE[2] = {0, 25};
//   constexpr static int CONDITIONAL_EXECUTION_RANGE[2] = {0, 1};
//
// -- sub-seed index 0 (alpha), index 1 (beta), index 2 (conditional_execution). Unlike alpha/
// beta, conditional_execution's own init() overload (BrightnessNode::init(FloatParam*,
// FloatParam*, IntParam*), node_brightness.cpp) has an explicit null-guard:
//
//   if (conditional_execution) _conditional_execution.set_param(core(conditional_execution));
//   else _conditional_execution.set_param(CONDITIONAL_EXECUTION_RANGE[1]);  // always execute
//
// so passing nullptr (as this test does, matching rocalBrightness's own default) still consumes
// sub-seed index 2 at construction (the slot is never skipped -- see seeded_random.hpp), but the
// drawn value is then immediately discarded and overridden to literal 1 ("always execute"),
// same as brightness_fixed_test.cpp's own conditional_execution=1. This test's seq.next() call
// for index 2 is therefore made but its result intentionally unused.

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

// Copied from node_brightness.h's private ALPHA_RANGE/BETA_RANGE (see file comment above).
constexpr float kAlphaRangeStart = 0.1f, kAlphaRangeEnd = 1.95f;
constexpr float kBetaRangeStart = 0.f, kBetaRangeEnd = 25.f;

class BrightnessTest : public SkipListTest<TestConfig> {};

TEST_P(BrightnessTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalBrightness(ctx, input, /*is_output=*/true, /*alpha=*/nullptr, /*beta=*/nullptr,
                        /*conditional_execution=*/nullptr);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> alphas =
        ReplicateUniformDrawArray<float>(kAlphaRangeStart, kAlphaRangeEnd, seq.next(), decoded.n);
    const std::vector<float> betas =
        ReplicateUniformDrawArray<float>(kBetaRangeStart, kBetaRangeEnd, seq.next(), decoded.n);
    seq.next();  // conditional_execution: drawn then discarded -- see file comment above.

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    PinnedArray betaStorage(decoded.n * sizeof(float));
    auto* alpha = reinterpret_cast<float*>(alphaStorage.data());
    auto* beta = reinterpret_cast<float*>(betaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        alpha[i] = alphas[i];
        beta[i] = betas[i];
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_brightness(srcPtr, srcDesc, dstPtr, dstDesc, alpha, beta, roi,
                                           roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, BrightnessTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
