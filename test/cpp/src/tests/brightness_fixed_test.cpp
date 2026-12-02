/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #2 of 10: the plan's own worked example (Sec 3.2's full walkthrough is
// written against this exact op). Ports the intent of unit_tests.cpp's case 32
// ("Running rocalBrightnessFixed").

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

struct BrightnessParams {
    float alpha;  // contrast multiplier
    float beta;   // brightness offset
    std::string name() const { return "alpha" + num_token(alpha) + "_beta" + num_token(beta); }
};

using Param = WithParams<BrightnessParams>;
class BrightnessFixedTest : public SkipListTest<Param> {};

TEST_P(BrightnessFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const BrightnessParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalBrightnessFixed(ctx, input, op.alpha, op.beta, /*is_output=*/true,
                             /*conditional_execution=*/1, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    PinnedArray betaStorage(decoded.n * sizeof(float));
    auto* alpha = reinterpret_cast<float*>(alphaStorage.data());
    auto* beta = reinterpret_cast<float*>(betaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        alpha[i] = op.alpha;
        beta[i] = op.beta;
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_brightness(srcPtr, srcDesc, dstPtr, dstDesc, alpha, beta, roi,
                                           roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, BrightnessFixedTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<BrightnessParams>{{1.5f, 20.f}, {0.5f, 0.f}, {1.f, 0.f}})),
    op_config_name<BrightnessParams>);

}  // namespace
