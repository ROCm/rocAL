/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 34
// ("Running rocalContrastFixed", legacy values contrast_factor=30, contrast_center=80).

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

struct ContrastParams {
    float factor, center;
    std::string name() const { return "f" + num_token(factor) + "_c" + num_token(center); }
};

using Param = WithParams<ContrastParams>;
class ContrastFixedTest : public SkipListTest<Param> {};

TEST_P(ContrastFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ContrastParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalContrastFixed(ctx, input, op.factor, op.center, /*is_output=*/true, ROCAL_NONE,
                           ROCAL_UINT8);
    });

    PinnedArray factorStorage(decoded.n * sizeof(float));
    PinnedArray centerStorage(decoded.n * sizeof(float));
    auto* factor = reinterpret_cast<float*>(factorStorage.data());
    auto* center = reinterpret_cast<float*>(centerStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        factor[i] = op.factor;
        center[i] = op.center;
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_contrast(srcPtr, srcDesc, dstPtr, dstDesc, factor, center, roi,
                                         roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, ContrastFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<ContrastParams>{{30.f, 80.f}, {1.f, 0.f}})),
    op_config_name<ContrastParams>);

}  // namespace
