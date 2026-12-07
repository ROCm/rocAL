/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 38
// ("Running rocalVignetteFixed", legacy value sdev=50).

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

struct VignetteParams {
    float sdev;
    std::string name() const { return "sdev" + num_token(sdev); }
};

using Param = WithParams<VignetteParams>;
class VignetteFixedTest : public SkipListTest<Param> {};

TEST_P(VignetteFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const VignetteParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalVignetteFixed(ctx, input, op.sdev, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray sdevStorage(decoded.n * sizeof(float));
    auto* sdev = reinterpret_cast<float*>(sdevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) sdev[i] = op.sdev;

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

INSTANTIATE_TEST_SUITE_P(
    Image_Effects, VignetteFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<VignetteParams>{{50.f}, {10.f}})),
    op_config_name<VignetteParams>);

}  // namespace
