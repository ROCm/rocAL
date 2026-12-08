/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 50
// ("Running rocalColorTwistFixed", legacy values alpha=0.2, beta=10.0, hue=100.0, sat=0.25).
// RGB-only grid: case 50 is in unit_tests.cpp's own rgb==0 invalid-combination guard (lines
// 593-603).
//
// Param order confirmed via MIVisionX's amd_rpp/source/tensor/ColorTwist.cpp (rppt_color_twist
// call site) and rocAL's own node_color_twist.cpp: rocalColorTwistFixed's alpha/beta map
// positionally onto rppt_color_twist's brightnessTensor/contrastTensor slots (not merely
// same-named parameters -- node_color_twist.cpp's ColorTwistNode::init(alpha, beta, hue, sat)
// feeds _alpha into the same array vxExtRppColorTwist passes where ColorTwist.cpp reads
// data->pAlpha into rppt_color_twist's brightness-slot argument).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

struct ColorTwistParams {
    float alpha, beta, hue, sat;
    std::string name() const {
        return "a" + num_token(alpha) + "_b" + num_token(beta) + "_h" + num_token(hue) + "_s" +
              num_token(sat);
    }
};

using Param = WithParams<ColorTwistParams>;
class ColorTwistFixedTest : public SkipListTest<Param> {};

TEST_P(ColorTwistFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ColorTwistParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorTwistFixed(ctx, input, op.alpha, op.beta, op.hue, op.sat, /*is_output=*/true,
                             ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    PinnedArray betaStorage(decoded.n * sizeof(float));
    PinnedArray hueStorage(decoded.n * sizeof(float));
    PinnedArray satStorage(decoded.n * sizeof(float));
    auto* alpha = reinterpret_cast<float*>(alphaStorage.data());
    auto* beta = reinterpret_cast<float*>(betaStorage.data());
    auto* hue = reinterpret_cast<float*>(hueStorage.data());
    auto* sat = reinterpret_cast<float*>(satStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        alpha[i] = op.alpha;
        beta[i] = op.beta;
        hue[i] = op.hue;
        sat[i] = op.sat;
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_color_twist(srcPtr, srcDesc, dstPtr, dstDesc, alpha, beta, hue, sat, roi,
                                    roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, ColorTwistFixedTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB}),
        std::vector<ColorTwistParams>{{0.2f, 10.f, 100.f, 0.25f}, {1.f, 0.f, 0.f, 1.f}})),
    op_config_name<ColorTwistParams>);

}  // namespace
