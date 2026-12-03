/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 33
// ("Running rocalGammaFixed", legacy value gamma=0.5).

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

struct GammaParams {
    float gamma;
    std::string name() const { return "g" + num_token(gamma); }
};

using Param = WithParams<GammaParams>;
class GammaFixedTest : public SkipListTest<Param> {};

TEST_P(GammaFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const GammaParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalGammaFixed(ctx, input, op.gamma, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray gammaStorage(decoded.n * sizeof(float));
    auto* gamma = reinterpret_cast<float*>(gammaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) gamma[i] = op.gamma;

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_gamma_correction(srcPtr, srcDesc, dstPtr, dstDesc, gamma, roi,
                                                 roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, GammaFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<GammaParams>{{0.5f}, {1.f}, {2.2f}})),
    op_config_name<GammaParams>);

}  // namespace
