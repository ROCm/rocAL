/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalHue. RGB-only, same
// reason hue_fixed_test.cpp is (hue is not meaningful on a 1-channel image). HueNode declares
// exactly one ParameterVX<float> member (node_hue.h/.cpp):
//
//   HueNode::HueNode(...) : Node(...), _hue(HUE_RANGE[0], HUE_RANGE[1]) {}
//   constexpr static float HUE_RANGE[2] = {-359.0, 359.0};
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

// Copied from node_hue.h's private HUE_RANGE (see file comment above).
constexpr float kHueRangeStart = -359.f, kHueRangeEnd = 359.f;

class HueTest : public SkipListTest<TestConfig> {};

TEST_P(HueTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalHue(ctx, input, /*is_output=*/true, /*hue=*/nullptr, ROCAL_NONE, ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> hues =
        ReplicateUniformDrawArray<float>(kHueRangeStart, kHueRangeEnd, seq.next(), decoded.n);

    PinnedArray hueStorage(decoded.n * sizeof(float));
    auto* hue = reinterpret_cast<float*>(hueStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) hue[i] = hues[i];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_hue(srcPtr, srcDesc, dstPtr, dstDesc, hue, roi, roiType,
                                    h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, HueTest, ::testing::ValuesIn(make_configs({Color::RGB})),
                         config_param_name);

}  // namespace
