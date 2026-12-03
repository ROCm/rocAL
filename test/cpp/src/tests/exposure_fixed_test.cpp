/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 46
// ("Running rocalExposureFixed", legacy value exposure_factor=1).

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

struct ExposureParams {
    float factor;
    std::string name() const { return "f" + num_token(factor); }
};

using Param = WithParams<ExposureParams>;
class ExposureFixedTest : public SkipListTest<Param> {};

TEST_P(ExposureFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ExposureParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalExposureFixed(ctx, input, op.factor, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray factorStorage(decoded.n * sizeof(float));
    auto* factor = reinterpret_cast<float*>(factorStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) factor[i] = op.factor;

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_exposure(srcPtr, srcDesc, dstPtr, dstDesc, factor, roi, roiType,
                                         h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, ExposureFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<ExposureParams>{{1.f}, {0.5f}, {-0.5f}})),
    op_config_name<ExposureParams>);

}  // namespace
