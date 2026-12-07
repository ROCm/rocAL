/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #1 of 10 (plan Sec 3.2 table): the geometric baseline. Ports the intent of
// unit_tests.cpp's case 31 ("Running rocalRotateFixed") using this slice's DecodeFixture / RunOp /
// CallRpp data flow instead of a PNG golden.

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

struct RotateParams {
    float angle;
    std::string name() const { return "a" + num_token(angle); }
};

using Param = WithParams<RotateParams>;
class RotateFixedTest : public SkipListTest<Param> {};

TEST_P(RotateFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const RotateParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    // rocalRotateFixed's `angle` scalar is expected to flow straight into RPP's per-image angle
    // tensor unchanged (rocAL's RotateNode is a thin wrapper over rppt_rotate) -- i.e. no sign or
    // unit conversion is expected here. If that is wrong, this test is exactly what will show it.
    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalRotateFixed(ctx, input, op.angle, /*is_output=*/true, cfg.size.w, cfg.size.h,
                         ROCAL_LINEAR_INTERPOLATION, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray angleStorage(decoded.n * sizeof(float));
    auto* angle = reinterpret_cast<float*>(angleStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) angle[i] = op.angle;

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, cfg.size.h, cfg.size.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_rotate(srcPtr, srcDesc, dstPtr, dstDesc, angle, BILINEAR, roi,
                                       roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, RotateFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<RotateParams>{{0.f}, {45.f}, {90.f}, {180.f}})),
    op_config_name<RotateParams>);

}  // namespace
