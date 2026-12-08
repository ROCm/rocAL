/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalNonLinearBlend. Its
// second input is a graph-internal (is_output=false) rotated copy of the decoded tensor, built
// with rocalRotateFixed (an explicit, non-random angle) exactly like
// non_linear_blend_fixed_test.cpp -- so RotateNode's own _angle member is still constructed
// first in this pipeline, consuming sub-seed index 0 (its value is immediately overridden by
// set_param() and never used by either side here -- see seeded_random.hpp's file comment on why
// construction always consumes a slot regardless of Fixed/random use). NonLinearBlendNode's own
// ParameterVX<float> member is constructed second, so it lands on sub-seed index 1:
//
//   NonLinearBlendNode::NonLinearBlendNode(...) : Node(...), _std_dev(STDDEV_RANGE[0],
//   STDDEV_RANGE[1]) {}
//   constexpr static float STDDEV_RANGE[2] = {0.05f, 0.50f};
//
// Known HIP defect carried forward from NonLinearBlendFixedTest_hip (skip_list.hpp): the same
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
// Copied from node_non_linear_blend.h's private STDDEV_RANGE (see file comment above).
constexpr float kStddevRangeStart = 0.05f, kStddevRangeEnd = 0.50f;

class NonLinearBlendTest : public SkipListTest<TestConfig> {};

TEST_P(NonLinearBlendTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        RocalTensor input2 =
            rocalRotateFixed(ctx, input, kSecondInputRotationDegrees, /*is_output=*/false);
        rocalNonLinearBlend(ctx, input, input2, /*is_output=*/true, /*stddev=*/nullptr,
                            ROCAL_NONE, ROCAL_UINT8);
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

    // See file comment: RotateFixed's _angle consumes sub-seed index 0 first (discarded; its
    // value is overridden); NonLinearBlendNode's own _std_dev is constructed second, index 1.
    SeededDrawSequence seq(kSeed);
    seq.next();
    const std::vector<float> stddevs = ReplicateUniformDrawArray<float>(
        kStddevRangeStart, kStddevRangeEnd, seq.next(), decoded.n);

    PinnedArray stddevStorage(decoded.n * sizeof(float));
    auto* stddev = reinterpret_cast<float*>(stddevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) stddev[i] = stddevs[i];

    const std::vector<std::uint8_t> expected = CallRpp2(
        cfg, decoded, rotatedTensor, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t src1Ptr, RppPtr_t src2Ptr,
            RpptDescPtr dstDesc, RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType,
            RppBackend backend) {
            return rppt_non_linear_blend(src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, stddev, roi,
                                         roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, NonLinearBlendTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
