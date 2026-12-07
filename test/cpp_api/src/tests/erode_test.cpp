/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 73
// ("Running rocalErode", legacy kernel_size=3). Known defect (plan's "Already-known defects to
// carry forward" section): "confirmed real mismatches on specific backend/color combos, not yet
// corroborated by RPP's own skip list -- expect to reproduce these and add tracked skip-list
// entries." Mirrors dilate_test.cpp's structure exactly (same node family, opposite
// morphological direction).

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

struct ErodeParams {
    unsigned kernelSize;
    std::string name() const { return "k" + std::to_string(kernelSize); }
};

using Param = WithParams<ErodeParams>;
class ErodeTest : public SkipListTest<Param> {};

TEST_P(ErodeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ErodeParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalErode(ctx, input, /*is_output=*/true, op.kernelSize, ROCAL_NONE, ROCAL_UINT8);
    });

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_erode(srcPtr, srcDesc, dstPtr, dstDesc, op.kernelSize, roi,
                                      roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Filter, ErodeTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<ErodeParams>{{3u}, {5u}})),
    op_config_name<ErodeParams>);

}  // namespace
