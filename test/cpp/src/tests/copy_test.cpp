/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 23
// ("Running rocalCopy"). rppt_copy takes no ROI or extra parameters (confirmed via
// rppt_tensor_data_exchange_operations.h) -- a bitwise passthrough, so kExact applies rather than
// kRoundingTolerance.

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

struct CopyParams {
    std::string name() const { return ""; }
};

using Param = WithParams<CopyParams>;
class CopyTest : public SkipListTest<Param> {};

TEST_P(CopyTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalCopy(ctx, input, /*is_output=*/true);
    });

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr /*roi*/, RpptRoiType /*roiType*/,
                    RppBackend backend) {
                    return rppt_copy(srcPtr, srcDesc, dstPtr, dstDesc, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(
    Image_DataExchange, CopyTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<CopyParams>{{}})),
    op_config_name<CopyParams>);

}  // namespace
