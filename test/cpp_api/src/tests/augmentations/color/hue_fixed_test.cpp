/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 48
// ("Running rocalHueFixed", legacy value hue=150). RGB-only grid: case 48 is in unit_tests.cpp's
// own rgb==0 invalid-combination guard (lines 593-603) -- hue is not a meaningful transform on a
// 1-channel image, so this test never offers a Color::Gray config, matching that guard's intent
// rather than skip-listing a case that was never meant to exist.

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

struct HueParams {
    float hue;
    std::string name() const { return "h" + num_token(hue); }
};

using Param = WithParams<HueParams>;
class HueFixedTest : public SkipListTest<Param> {};

TEST_P(HueFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const HueParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalHueFixed(ctx, input, op.hue, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray hueStorage(decoded.n * sizeof(float));
    auto* hue = reinterpret_cast<float*>(hueStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) hue[i] = op.hue;

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_hue(srcPtr, srcDesc, dstPtr, dstDesc, hue, roi, roiType,
                                    h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, HueFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB}),
                                    std::vector<HueParams>{{150.f}, {0.f}, {-90.f}})),
    op_config_name<HueParams>);

}  // namespace
