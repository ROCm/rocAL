/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalWater.
//
// Unlike every other op in this plan, Water has no pre-existing `*Fixed` sibling anywhere in
// test/cpp_api (confirmed: no water_fixed_test.cpp, no "WaterFixed" string anywhere in this
// directory) -- the port_remaining_op_switch_cases pass that ported every other op's Fixed
// counterpart first apparently never reached this one, despite TESTING.md's "Random-parameter
// ops" section listing `Water` as having one. This test is therefore built directly from
// node_water.h/.cpp and rppt_water's own header (rppt_tensor_effects_augmentations.h), not
// ported from/cross-checked against an existing sibling test the way every other Wave 1-3 file
// was -- documented here, and in TESTING.md's update, as a gap this plan's own implementation
// closes rather than one it inherited pre-validated.
//
// WaterNode declares six *independent* ParameterVX<float> members, in this construction order
// (node_water.h/.cpp):
//
//   WaterNode::WaterNode(...) : Node(...), _amplitude_x(AMPLITUDE_RANGE[0], AMPLITUDE_RANGE[1]),
//   _amplitude_y(AMPLITUDE_RANGE[0], AMPLITUDE_RANGE[1]), _frequency_x(FREQUENCY_RANGE[0],
//   FREQUENCY_RANGE[1]), _frequency_y(FREQUENCY_RANGE[0], FREQUENCY_RANGE[1]),
//   _phase_x(PHASE_RANGE[0], PHASE_RANGE[1]), _phase_y(PHASE_RANGE[0], PHASE_RANGE[1]) {}
//   constexpr static float AMPLITUDE_RANGE[2] = {0.0, 10.0};
//   constexpr static float FREQUENCY_RANGE[2] = {0.0, 10.0};
//   constexpr static float PHASE_RANGE[2] = {0.0, 20.0};
//
// -- sub-seed index 0 (amplitude_x), 1 (amplitude_y), 2 (frequency_x), 3 (frequency_y),
// 4 (phase_x), 5 (phase_y) -- resolving the plan's own open question for this op ("confirm
// whether all 6 ParameterVX members are truly independent draws") to yes: six distinct objects,
// no shared instance, even though amplitude_x/amplitude_y (and the two frequency/phase pairs)
// share the same *range constants*. No null-guard anywhere in WaterNode::init(FloatParam*,
// ...) -- all six are genuinely randomized.
//
// WaterNode::create_node() requires `vx_rpp` version >= 3.1.5 (VX_EXT_RPP_CHECK_VERSION(3, 1,
// 5), node_water.cpp) or THROWs when building the graph; confirmed satisfied by this
// environment's installed vx_rpp (3.3.3, vx_ext_rpp_version.h).
//
// Parameter order to the kernel: rppt_water's signature (amplitudeXTensor, amplitudeYTensor,
// frequencyXTensor, frequencyYTensor, phaseXTensor, phaseYTensor) matches rocalWater's/
// WaterNode::init()'s own (amplitude_x, amplitude_y, frequency_x, frequency_y, phase_x,
// phase_y) 1:1 -- no reordering anywhere, confirmed directly from both headers.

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

// Copied from node_water.h's private *_RANGE constants (see file comment above).
constexpr float kAmplitudeRangeStart = 0.f, kAmplitudeRangeEnd = 10.f;
constexpr float kFrequencyRangeStart = 0.f, kFrequencyRangeEnd = 10.f;
constexpr float kPhaseRangeStart = 0.f, kPhaseRangeEnd = 20.f;

class WaterTest : public SkipListTest<TestConfig> {};

TEST_P(WaterTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalWater(ctx, input, /*is_output=*/true, /*amplitude_x=*/nullptr,
                  /*amplitude_y=*/nullptr, /*frequency_x=*/nullptr, /*frequency_y=*/nullptr,
                  /*phase_x=*/nullptr, /*phase_y=*/nullptr);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> amplitudeXs = ReplicateUniformDrawArray<float>(
        kAmplitudeRangeStart, kAmplitudeRangeEnd, seq.next(), decoded.n);
    const std::vector<float> amplitudeYs = ReplicateUniformDrawArray<float>(
        kAmplitudeRangeStart, kAmplitudeRangeEnd, seq.next(), decoded.n);
    const std::vector<float> frequencyXs = ReplicateUniformDrawArray<float>(
        kFrequencyRangeStart, kFrequencyRangeEnd, seq.next(), decoded.n);
    const std::vector<float> frequencyYs = ReplicateUniformDrawArray<float>(
        kFrequencyRangeStart, kFrequencyRangeEnd, seq.next(), decoded.n);
    const std::vector<float> phaseXs =
        ReplicateUniformDrawArray<float>(kPhaseRangeStart, kPhaseRangeEnd, seq.next(), decoded.n);
    const std::vector<float> phaseYs =
        ReplicateUniformDrawArray<float>(kPhaseRangeStart, kPhaseRangeEnd, seq.next(), decoded.n);

    PinnedArray amplitudeXStorage(decoded.n * sizeof(float));
    PinnedArray amplitudeYStorage(decoded.n * sizeof(float));
    PinnedArray frequencyXStorage(decoded.n * sizeof(float));
    PinnedArray frequencyYStorage(decoded.n * sizeof(float));
    PinnedArray phaseXStorage(decoded.n * sizeof(float));
    PinnedArray phaseYStorage(decoded.n * sizeof(float));
    auto* amplitudeX = reinterpret_cast<float*>(amplitudeXStorage.data());
    auto* amplitudeY = reinterpret_cast<float*>(amplitudeYStorage.data());
    auto* frequencyX = reinterpret_cast<float*>(frequencyXStorage.data());
    auto* frequencyY = reinterpret_cast<float*>(frequencyYStorage.data());
    auto* phaseX = reinterpret_cast<float*>(phaseXStorage.data());
    auto* phaseY = reinterpret_cast<float*>(phaseYStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        amplitudeX[i] = amplitudeXs[i];
        amplitudeY[i] = amplitudeYs[i];
        frequencyX[i] = frequencyXs[i];
        frequencyY[i] = frequencyYs[i];
        phaseX[i] = phaseXs[i];
        phaseY[i] = phaseYs[i];
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_water(srcPtr, srcDesc, dstPtr, dstDesc, amplitudeX, amplitudeY,
                              frequencyX, frequencyY, phaseX, phaseY, roi, roiType, h.handle(),
                              backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, WaterTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
