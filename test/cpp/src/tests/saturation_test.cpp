/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalSaturation. RGB-only,
// same reason saturation_fixed_test.cpp is. SaturationNode declares exactly one
// ParameterVX<float> member (node_saturation.h/.cpp):
//
//   SaturationNode::SaturationNode(...) : Node(...), _sat(SAT_RANGE[0], SAT_RANGE[1]) {}
//   constexpr static float SAT_RANGE[2] = {-0.5, 0.5};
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

// Copied from node_saturation.h's private SAT_RANGE (see file comment above).
constexpr float kSatRangeStart = -0.5f, kSatRangeEnd = 0.5f;

class SaturationTest : public SkipListTest<TestConfig> {};

TEST_P(SaturationTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalSaturation(ctx, input, /*is_output=*/true, /*saturation=*/nullptr, ROCAL_NONE,
                        ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> saturations =
        ReplicateUniformDrawArray<float>(kSatRangeStart, kSatRangeEnd, seq.next(), decoded.n);

    PinnedArray satStorage(decoded.n * sizeof(float));
    auto* saturation = reinterpret_cast<float*>(satStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) saturation[i] = saturations[i];

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_saturation(srcPtr, srcDesc, dstPtr, dstDesc, saturation, roi, roiType,
                                   h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, SaturationTest,
                         ::testing::ValuesIn(make_configs({Color::RGB})), config_param_name);

}  // namespace
