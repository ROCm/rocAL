/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 104
// ("Running rocalSolarizeFixed", legacy value threshold=0.5f). Threshold-compare-and-invert, no
// float accumulation on the kept path, so kExact applies.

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

struct SolarizeParams {
    float threshold;
    std::string name() const { return "t" + num_token(threshold); }
};

using Param = WithParams<SolarizeParams>;
class SolarizeFixedTest : public SkipListTest<Param> {};

TEST_P(SolarizeFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const SolarizeParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalSolarizeFixed(ctx, input, op.threshold, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray thresholdStorage(decoded.n * sizeof(float));
    auto* threshold = reinterpret_cast<float*>(thresholdStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) threshold[i] = op.threshold;

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_solarize(srcPtr, srcDesc, dstPtr, dstDesc, threshold, roi, roiType,
                                         h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Effects, SolarizeFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<SolarizeParams>{{0.5f}, {0.f}, {1.f}})),
    op_config_name<SolarizeParams>);

}  // namespace
