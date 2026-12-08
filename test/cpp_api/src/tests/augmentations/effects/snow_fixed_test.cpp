/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 5 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 41
// ("Running rocalSnowFixed", legacy snow=1.0, brightness_coefficient=2.5, dark_mode=0 default).
// rppt_snow takes no seed -- this effect is a deterministic, procedural brightening/threshold
// pattern, not RNG-based, confirmed from its own signature (no seed-shaped parameter anywhere).
//
// Parameter order check: node_snow.cpp's SnowNode::init(snow_threshold, brightness_coefficient,
// dark_mode) maps rocalSnowFixed's positional (snow, brightness_coefficient, dark_mode) 1:1, but
// its vxExtRppSnow call passes them to the kernel as (brightness_coefficient, snow_threshold,
// dark_mode) -- the SAME order rppt_snow's own signature
// (brightnessCoefficient, snowThreshold, darkMode) expects, so no swap bug, just two parameters
// whose rocAL-API-visible order differs from their RPP-kernel order.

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

constexpr float kSnow = 1.0f, kBrightnessCoefficient = 2.5f;
constexpr int kDarkMode = 0;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class SnowFixedTest : public SkipListTest<Param> {};

TEST_P(SnowFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalSnowFixed(ctx, input, kSnow, /*is_output=*/true, kBrightnessCoefficient, kDarkMode);
    });

    PinnedArray brightnessStorage(decoded.n * sizeof(float));
    PinnedArray snowStorage(decoded.n * sizeof(float));
    PinnedArray darkModeStorage(decoded.n * sizeof(Rpp32s));
    auto* brightness = reinterpret_cast<float*>(brightnessStorage.data());
    auto* snow = reinterpret_cast<float*>(snowStorage.data());
    auto* darkMode = reinterpret_cast<Rpp32s*>(darkModeStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        brightness[i] = kBrightnessCoefficient;
        snow[i] = kSnow;
        darkMode[i] = kDarkMode;
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_snow(srcPtr, srcDesc, dstPtr, dstDesc, brightness, snow, darkMode,
                                     roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, SnowFixedTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
