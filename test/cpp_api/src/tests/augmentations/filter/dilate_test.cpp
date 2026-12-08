/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 72
// ("Running rocalDilate", legacy kernel_size=3).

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

struct DilateParams {
    unsigned kernelSize;
    std::string name() const { return "k" + std::to_string(kernelSize); }
};

using Param = WithParams<DilateParams>;
class DilateTest : public SkipListTest<Param> {};

TEST_P(DilateTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const DilateParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalDilate(ctx, input, /*is_output=*/true, op.kernelSize, ROCAL_NONE, ROCAL_UINT8);
    });

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_dilate(srcPtr, srcDesc, dstPtr, dstDesc, op.kernelSize, roi,
                                      roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Filter, DilateTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<DilateParams>{{3u}, {5u}})),
    op_config_name<DilateParams>);

}  // namespace
