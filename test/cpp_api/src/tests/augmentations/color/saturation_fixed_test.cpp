/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 49
// ("Running rocalSaturationFixed", legacy value saturation=0.3). RGB-only grid: case 49 is in
// unit_tests.cpp's own rgb==0 invalid-combination guard (lines 593-603), same rationale as
// hue_fixed_test.cpp.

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

struct SaturationParams {
    float saturation;
    std::string name() const { return "s" + num_token(saturation); }
};

using Param = WithParams<SaturationParams>;
class SaturationFixedTest : public SkipListTest<Param> {};

TEST_P(SaturationFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const SaturationParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalSaturationFixed(ctx, input, op.saturation, /*is_output=*/true, ROCAL_NONE,
                             ROCAL_UINT8);
    });

    PinnedArray satStorage(decoded.n * sizeof(float));
    auto* saturation = reinterpret_cast<float*>(satStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) saturation[i] = op.saturation;

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_saturation(srcPtr, srcDesc, dstPtr, dstDesc, saturation, roi, roiType,
                                   h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, SaturationFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB}),
                                    std::vector<SaturationParams>{{0.3f}, {1.f}, {0.f}})),
    op_config_name<SaturationParams>);

}  // namespace
