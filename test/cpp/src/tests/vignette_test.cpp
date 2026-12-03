/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalVignette. VignetteNode
// declares exactly one ParameterVX<float> member (node_vignette.h/.cpp):
//
//   VignetteNode::VignetteNode(...) : Node(...), _sdev(SDEV_RANGE[0], SDEV_RANGE[1]) {}
//   constexpr static float SDEV_RANGE[2] = {40, 60};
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

// Copied from node_vignette.h's private SDEV_RANGE (see file comment above).
constexpr float kSdevRangeStart = 40.f, kSdevRangeEnd = 60.f;

class VignetteTest : public SkipListTest<TestConfig> {};

TEST_P(VignetteTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalVignette(ctx, input, /*is_output=*/true, /*sdev=*/nullptr, ROCAL_NONE, ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> sdevs =
        ReplicateUniformDrawArray<float>(kSdevRangeStart, kSdevRangeEnd, seq.next(), decoded.n);

    PinnedArray sdevStorage(decoded.n * sizeof(float));
    auto* sdev = reinterpret_cast<float*>(sdevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) sdev[i] = sdevs[i];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_vignette(srcPtr, srcDesc, dstPtr, dstDesc, sdev, roi, roiType,
                                         h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, VignetteTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
