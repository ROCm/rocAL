/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 65
// ("Running rocalColorCastFixed", legacy alpha=0.5, rgb={12,0,100}). RGB-only: RpptRGB is always
// a 3-byte struct regardless of channel count, and applying a tri-channel "color cast" to a
// 1-channel grayscale image has no sensible meaning (matches this slice's existing RGB-only
// treatment of Hue/Saturation/ColorTwist/ChannelPermute/ColorToGreyscale).
//
// Known issue (plan's "Already-known defects to carry forward" section): "TESTING.md flags this
// as passing the *old* comparator only because the stored golden was generated from an
// already-buggy RPP build. The new live-oracle approach should correctly surface the real
// defect this time -- expect a new skip-list entry, not a bug in the harness."
//
// node_color_cast.cpp's create_node() truncates each float rgb[i] straight to vx_uint8 (no
// rounding) before building the RpptRGB tensor -- ported here via static_cast<uint8_t> to match.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <array>
#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

constexpr float kAlpha = 0.5f;
constexpr std::array<float, 3> kRgb = {12.0f, 0.0f, 100.0f};

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class ColorCastFixedTest : public SkipListTest<Param> {};

TEST_P(ColorCastFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    std::vector<float> rgbVec(kRgb.begin(), kRgb.end());
    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorCastFixed(ctx, input, kAlpha, rgbVec, /*is_output=*/true, ROCAL_NONE,
                            ROCAL_UINT8);
    });

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    auto* alpha = reinterpret_cast<float*>(alphaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) alpha[i] = kAlpha;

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

INSTANTIATE_TEST_SUITE_P(Image_Color, ColorCastFixedTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
