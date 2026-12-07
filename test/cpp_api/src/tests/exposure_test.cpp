/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalExposure.
// ExposureNode declares exactly one ParameterVX<float> member (node_exposure.h/.cpp):
//
//   ExposureNode::ExposureNode(...) : Node(...), _exposure_factor(EXPOSURE_FACTOR_RANGE[0],
//   EXPOSURE_FACTOR_RANGE[1]) {}
//   constexpr static float EXPOSURE_FACTOR_RANGE[2] = {0.15, 0.95};
//
// -- this pipeline's only ParameterFactory consumer, sub-seed index 0.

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

// Copied from node_exposure.h's private EXPOSURE_FACTOR_RANGE (see file comment above).
constexpr float kFactorRangeStart = 0.15f, kFactorRangeEnd = 0.95f;

class ExposureTest : public SkipListTest<TestConfig> {};

TEST_P(ExposureTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalExposure(ctx, input, /*is_output=*/true, /*exposure_factor=*/nullptr, ROCAL_NONE,
                      ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> factors = ReplicateUniformDrawArray<float>(
        kFactorRangeStart, kFactorRangeEnd, seq.next(), decoded.n);

    PinnedArray factorStorage(decoded.n * sizeof(float));
    auto* factor = reinterpret_cast<float*>(factorStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) factor[i] = factors[i];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_exposure(srcPtr, srcDesc, dstPtr, dstDesc, factor, roi, roiType,
                                         h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, ExposureTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
