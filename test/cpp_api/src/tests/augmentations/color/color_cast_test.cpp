/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalColorCast. RGB-only,
// same reason color_cast_fixed_test.cpp is. rocalColorCast's `rgb` argument is a plain
// std::vector<float>& (not ParameterVX-backed at all) in both the Fixed and non-Fixed API, so it
// stays a literal constant here, identical to color_cast_fixed_test.cpp's kRgb -- only `alpha`
// is randomized. ColorCastNode declares exactly one ParameterVX<float> member
// (node_color_cast.h/.cpp):
//
//   ColorCastNode::ColorCastNode(...) : Node(...), _alpha(ALPHA_RANGE[0], ALPHA_RANGE[1]) {}
//   constexpr static float ALPHA_RANGE[2] = {0.0, 1.0};
//
// -- this pipeline's only ParameterFactory consumer, sub-seed index 0.
//
// node_color_cast.cpp's create_node() truncates each float rgb[i] straight to vx_uint8 (no
// rounding) before building the RpptRGB tensor -- ported here via static_cast<uint8_t>, same as
// color_cast_fixed_test.cpp.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <array>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/seeded_random.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

// Copied from node_color_cast.h's private ALPHA_RANGE (see file comment above).
constexpr float kAlphaRangeStart = 0.f, kAlphaRangeEnd = 1.f;
constexpr std::array<float, 3> kRgb = {12.0f, 0.0f, 100.0f};

class ColorCastTest : public SkipListTest<TestConfig> {};

TEST_P(ColorCastTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    std::vector<float> rgbVec(kRgb.begin(), kRgb.end());
    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorCast(ctx, input, /*is_output=*/true, /*alpha=*/nullptr, rgbVec, ROCAL_NONE,
                       ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> alphas = ReplicateUniformDrawArray<float>(
        kAlphaRangeStart, kAlphaRangeEnd, seq.next(), decoded.n);

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    auto* alpha = reinterpret_cast<float*>(alphaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) alpha[i] = alphas[i];

    PinnedArray rgbStorage(decoded.n * sizeof(RpptRGB));
    auto* rgb = reinterpret_cast<RpptRGB*>(rgbStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        rgb[i].R = static_cast<Rpp8u>(kRgb[0]);
        rgb[i].G = static_cast<Rpp8u>(kRgb[1]);
        rgb[i].B = static_cast<Rpp8u>(kRgb[2]);
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_color_cast(srcPtr, srcDesc, dstPtr, dstDesc, rgb, alpha, roi,
                                           roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, ColorCastTest,
                         ::testing::ValuesIn(make_configs({Color::RGB})), config_param_name);

}  // namespace
