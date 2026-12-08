/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalBlend. Its second
// input is a graph-internal (is_output=false) rotated copy of the decoded tensor, built with
// rocalRotateFixed (an explicit, non-random angle) exactly like blend_fixed_test.cpp -- so
// RotateNode's own _angle member is still constructed first in this pipeline, consuming
// sub-seed index 0 (discarded; its value is overridden, never used by either side here -- see
// seeded_random.hpp). BlendNode's own ParameterVX<float> member is constructed second, landing
// on sub-seed index 1:
//
//   BlendNode::BlendNode(...) : Node(...), _ratio(RATIO_RANGE[0], RATIO_RANGE[1]) {}
//   constexpr static float RATIO_RANGE[2] = {0.1, 0.9};
//
// Known HIP defect carried forward from BlendFixedTest_hip (skip_list.hpp): the same
// rotate(is_output=false)-fed-into-a-second-node HIP bug affects this op identically, so this
// test's own HIP case is skip-listed too (see skip_list.hpp's new entry).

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

constexpr float kSecondInputRotationDegrees = 45.0f;
// Copied from node_blend.h's private RATIO_RANGE (see file comment above).
constexpr float kRatioRangeStart = 0.1f, kRatioRangeEnd = 0.9f;

class BlendTest : public SkipListTest<TestConfig> {};

TEST_P(BlendTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        RocalTensor input2 =
            rocalRotateFixed(ctx, input, kSecondInputRotationDegrees, /*is_output=*/false);
        rocalBlend(ctx, input, input2, /*is_output=*/true, /*ratio=*/nullptr, ROCAL_NONE,
                  ROCAL_UINT8);
    });

    PinnedArray angleStorage(decoded.n * sizeof(float));
    auto* angle = reinterpret_cast<float*>(angleStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) angle[i] = kSecondInputRotationDegrees;

    const std::vector<std::uint8_t> rotated =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_rotate(srcPtr, srcDesc, dstPtr, dstDesc, angle, BILINEAR, roi,
                                       roiType, h.handle(), backend);
                });
    const HostTensor rotatedTensor{decoded.n, decoded.h, decoded.w, decoded.c, rotated};

    // See file comment: RotateFixed's _angle consumes sub-seed index 0 first (discarded);
    // BlendNode's own _ratio is constructed second, index 1.
    SeededDrawSequence seq(kSeed);
    seq.next();
    const std::vector<float> ratios =
        ReplicateUniformDrawArray<float>(kRatioRangeStart, kRatioRangeEnd, seq.next(), decoded.n);

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    auto* blendAlpha = reinterpret_cast<float*>(alphaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) blendAlpha[i] = ratios[i];

    const std::vector<std::uint8_t> expected = CallRpp2(
        cfg, decoded, rotatedTensor, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t src1Ptr, RppPtr_t src2Ptr,
            RpptDescPtr dstDesc, RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType,
            RppBackend backend) {
            return rppt_blend(src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, blendAlpha, roi,
                              roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, BlendTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
