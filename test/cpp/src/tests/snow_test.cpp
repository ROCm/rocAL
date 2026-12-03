/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalSnow. SnowNode
// declares three ParameterVX members, in this order (node_snow.h/.cpp):
//
//   SnowNode::SnowNode(...) : Node(...), _snow_value(SNOW_VALUE_RANGE[0], SNOW_VALUE_RANGE[1]),
//   _brightness_coefficient(BRIGHTNESS_COEFFICIENT_RANGE[0], BRIGHTNESS_COEFFICIENT_RANGE[1]),
//   _dark_mode(DARK_MODE_RANGE[0], DARK_MODE_RANGE[1]) {}
//   constexpr static float SNOW_VALUE_RANGE[2] = {0.1, 0.8};
//   constexpr static float BRIGHTNESS_COEFFICIENT_RANGE[2] = {1.0, 4.0};
//   constexpr static int DARK_MODE_RANGE[2] = {0, 1};
//
// -- sub-seed index 0 (snow_value), index 1 (brightness_coefficient), index 2 (dark_mode).
// Unlike BrightnessNode/GaussianNoiseNode's conditional_execution, SnowNode::init(FloatParam*,
// FloatParam*, IntParam*) (node_snow.cpp) has NO null-guard on dark_mode -- it's unconditionally
// `_dark_mode.set_param(core(dark_mode_param))`, and ParameterVX<T>::set_param(nullptr) is
// itself a no-op (parameter_vx.h), so passing nullptr genuinely leaves dark_mode's already-
// random value in place -- all three parameters are actually randomized here, none discarded.
//
// Parameter order to the kernel: node_snow.cpp's vxExtRppSnow call passes
// (brightness_coefficient, snow_value, dark_mode) -- the same order rppt_snow's own signature
// (brightnessCoefficient, snowThreshold, darkMode) expects, matching snow_fixed_test.cpp's own
// documented check. kExact, same as snow_fixed_test.cpp (deterministic procedural effect, no
// RNG inside the kernel itself).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/seeded_random.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

// Copied from node_snow.h's private *_RANGE constants (see file comment above).
constexpr float kSnowRangeStart = 0.1f, kSnowRangeEnd = 0.8f;
constexpr float kBrightnessRangeStart = 1.f, kBrightnessRangeEnd = 4.f;
constexpr int kDarkModeRangeStart = 0, kDarkModeRangeEnd = 1;

class SnowTest : public SkipListTest<TestConfig> {};

TEST_P(SnowTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalSnow(ctx, input, /*is_output=*/true, /*snow=*/nullptr,
                 /*brightness_coefficient=*/nullptr, /*dark_mode=*/nullptr);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> snows =
        ReplicateUniformDrawArray<float>(kSnowRangeStart, kSnowRangeEnd, seq.next(), decoded.n);
    const std::vector<float> brightnesses = ReplicateUniformDrawArray<float>(
        kBrightnessRangeStart, kBrightnessRangeEnd, seq.next(), decoded.n);
    const std::vector<int> darkModes = ReplicateUniformDrawArray<int>(
        kDarkModeRangeStart, kDarkModeRangeEnd, seq.next(), decoded.n);

    PinnedArray brightnessStorage(decoded.n * sizeof(float));
    PinnedArray snowStorage(decoded.n * sizeof(float));
    PinnedArray darkModeStorage(decoded.n * sizeof(Rpp32s));
    auto* brightness = reinterpret_cast<float*>(brightnessStorage.data());
    auto* snow = reinterpret_cast<float*>(snowStorage.data());
    auto* darkMode = reinterpret_cast<Rpp32s*>(darkModeStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        brightness[i] = brightnesses[i];
        snow[i] = snows[i];
        darkMode[i] = darkModes[i];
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

INSTANTIATE_TEST_SUITE_P(Image_Effects, SnowTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
