/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalColorTemp. RGB-only for
// the same reason color_temp_fixed_test.cpp is (rppt_color_temperature's white-balance math is
// undefined on a single luma channel). ColorTempNode declares exactly one ParameterVX<int>
// member:
//
//   ColorTempNode::ColorTempNode(...) : Node(...), _adjustment(ADJUSTMENT_RANGE[0],
//   ADJUSTMENT_RANGE[1]) {}
//   constexpr static int ADJUSTMENT_RANGE[2] = {-99, 99};
//
// (node_color_temperature.h/.cpp) -- this pipeline's only ParameterFactory consumer, sub-seed
// index 0. See seeded_random.hpp for the shared mechanism.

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

// Copied from node_color_temperature.h's private ADJUSTMENT_RANGE (see file comment above).
constexpr int kAdjustmentRangeStart = -99, kAdjustmentRangeEnd = 99;

class ColorTempTest : public SkipListTest<TestConfig> {};

TEST_P(ColorTempTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorTemp(ctx, input, /*is_output=*/true, /*adjustment=*/nullptr, ROCAL_NONE,
                       ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<int> adjustments = ReplicateUniformDrawArray<int>(
        kAdjustmentRangeStart, kAdjustmentRangeEnd, seq.next(), decoded.n);

    PinnedArray adjustmentStorage(decoded.n * sizeof(Rpp32s));
    auto* adjustment = reinterpret_cast<Rpp32s*>(adjustmentStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) adjustment[i] = adjustments[i];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_color_temperature(srcPtr, srcDesc, dstPtr, dstDesc, adjustment,
                                                  roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, ColorTempTest,
                         ::testing::ValuesIn(make_configs({Color::RGB})), config_param_name);

}  // namespace
