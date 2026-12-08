/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalColorJitter. HOST-only,
// same reason color_jitter_fixed_test.cpp is: rocal_api_augmentation.h's own doc comment is
// explicit that ColorJitter "Supported on the CPU backend only... On a GPU context this call
// fails" -- this grid is therefore a single hand-built HOST/RGB TestConfig, not
// make_configs()'s usual product, so a HIP case is never generated (not generated-then-skipped).
//
// ColorJitterNode declares four ParameterVX<float> members, in this order
// (node_color_jitter.h/.cpp):
//
//   ColorJitterNode::ColorJitterNode(...) : Node(...), _brightness(BRIGHTNESS_RANGE[0],
//   BRIGHTNESS_RANGE[1]), _contrast(CONTRAST_RANGE[0], CONTRAST_RANGE[1]),
//   _hue(HUE_RANGE[0], HUE_RANGE[1]), _saturation(SATURATION_RANGE[0], SATURATION_RANGE[1]) {}
//   constexpr static float BRIGHTNESS_RANGE[2] = {0.0f, 20.0f};
//   constexpr static float CONTRAST_RANGE[2] = {0.0f, 255.0f};
//   constexpr static float HUE_RANGE[2] = {0.0f, 359.0f};
//   constexpr static float SATURATION_RANGE[2] = {0.0f, 10.0f};
//
// -- sub-seed index 0 (brightness), 1 (contrast), 2 (hue), 3 (saturation). No null-guard
// anywhere in ColorJitterNode::init(FloatParam*, ...) (node_color_jitter.cpp) -- all four are
// genuinely randomized.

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

// Copied from node_color_jitter.h's private *_RANGE constants (see file comment above).
constexpr float kBrightnessRangeStart = 0.f, kBrightnessRangeEnd = 20.f;
constexpr float kContrastRangeStart = 0.f, kContrastRangeEnd = 255.f;
constexpr float kHueRangeStart = 0.f, kHueRangeEnd = 359.f;
constexpr float kSaturationRangeStart = 0.f, kSaturationRangeEnd = 10.f;

class ColorJitterTest : public SkipListTest<TestConfig> {};

TEST_P(ColorJitterTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorJitter(ctx, input, /*is_output=*/true, /*brightness=*/nullptr,
                         /*contrast=*/nullptr, /*hue=*/nullptr, /*saturation=*/nullptr);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> brightnesses = ReplicateUniformDrawArray<float>(
        kBrightnessRangeStart, kBrightnessRangeEnd, seq.next(), decoded.n);
    const std::vector<float> contrasts = ReplicateUniformDrawArray<float>(
        kContrastRangeStart, kContrastRangeEnd, seq.next(), decoded.n);
    const std::vector<float> hues =
        ReplicateUniformDrawArray<float>(kHueRangeStart, kHueRangeEnd, seq.next(), decoded.n);
    const std::vector<float> saturations = ReplicateUniformDrawArray<float>(
        kSaturationRangeStart, kSaturationRangeEnd, seq.next(), decoded.n);

    PinnedArray brightnessStorage(decoded.n * sizeof(float));
    PinnedArray contrastStorage(decoded.n * sizeof(float));
    PinnedArray hueStorage(decoded.n * sizeof(float));
    PinnedArray saturationStorage(decoded.n * sizeof(float));
    auto* brightness = reinterpret_cast<float*>(brightnessStorage.data());
    auto* contrast = reinterpret_cast<float*>(contrastStorage.data());
    auto* hue = reinterpret_cast<float*>(hueStorage.data());
    auto* saturation = reinterpret_cast<float*>(saturationStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        brightness[i] = brightnesses[i];
        contrast[i] = contrasts[i];
        hue[i] = hues[i];
        saturation[i] = saturations[i];
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_color_jitter(srcPtr, srcDesc, dstPtr, dstDesc, brightness, contrast, hue,
                                     saturation, roi, roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, ColorJitterTest,
    ::testing::ValuesIn(std::vector<TestConfig>{TestConfig{RPP_HOST_BACKEND, Color::RGB, kDefaultSize}}),
    config_param_name);

}  // namespace
