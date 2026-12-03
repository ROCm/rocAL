/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 68
// ("Running rocalNonLinearBlendFixed", legacy value stddev=50.0). Its second input is itself a
// graph-internal (is_output=false) rotated copy of the decoded tensor, exactly like
// blend_fixed_test.cpp's BlendFixedTest -- both pipelines below reproduce that same rotated-copy
// construction independently.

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

constexpr float kSecondInputRotationDegrees = 45.0f;

struct NonLinearBlendParams {
    float stddev;
    std::string name() const { return "stddev" + num_token(stddev); }
};

using Param = WithParams<NonLinearBlendParams>;
class NonLinearBlendFixedTest : public SkipListTest<Param> {};

TEST_P(NonLinearBlendFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const NonLinearBlendParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        RocalTensor input2 =
            rocalRotateFixed(ctx, input, kSecondInputRotationDegrees, /*is_output=*/false);
        rocalNonLinearBlendFixed(ctx, input, input2, op.stddev, /*is_output=*/true, ROCAL_NONE,
                                 ROCAL_UINT8);
    });

    // Independently reproduce the rotated second input via the oracle (same construction as
    // blend_fixed_test.cpp's BlendFixedTest).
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

    PinnedArray stddevStorage(decoded.n * sizeof(float));
    auto* stddev = reinterpret_cast<float*>(stddevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) stddev[i] = op.stddev;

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

INSTANTIATE_TEST_SUITE_P(
    Image_Color, NonLinearBlendFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<NonLinearBlendParams>{{50.0f}})),
    op_config_name<NonLinearBlendParams>);

}  // namespace
