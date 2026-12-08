/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 84
// ("Running rocalBitwiseOps NOT (single input)"). Unlike AND/OR/XOR (bitwise_ops_test.cpp), NOT
// takes a single real input -- node_bitwise_ops.cpp's create_node() only requires _inputs[0] for
// this op, and legacy unit_tests.cpp itself passes the same tensor twice purely to satisfy the
// API's two-input signature ("ignored internally"). Ported here using CallRpp (single input)
// against rppt_bitwise_not, not CallRpp2, since there is no genuine second input to construct.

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

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class BitwiseNotTest : public SkipListTest<Param> {};

TEST_P(BitwiseNotTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalBitwiseOps(ctx, input, input, /*is_output=*/true, ROCAL_BITWISE_NOT, ROCAL_NONE,
                        ROCAL_UINT8);
    });

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_bitwise_not(srcPtr, srcDesc, dstPtr, dstDesc, roi, roiType, h.handle(),
                                    backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Filter, BitwiseNotTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
