/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalShotNoise.
// rocalShotNoise's `seed` argument is a plain `int` (default 0, not ParameterVX-backed) for
// RPP's own kernel-level noise RNG -- passed through verbatim, same literal 0 as
// shot_noise_fixed_test.cpp's implicit default, on both sides. Only `noise_factor` is
// randomized via ParameterFactory. ShotNoiseNode declares exactly one ParameterVX<float> member
// (node_shot_noise.h/.cpp):
//
//   ShotNoiseNode::ShotNoiseNode(...) : Node(...), _noise_factor(NOISE_FACTOR_RANGE[0],
//   NOISE_FACTOR_RANGE[1]) {}
//   constexpr static float NOISE_FACTOR_RANGE[2] = {0.0, 100.0};
//
// -- this pipeline's only ParameterFactory consumer, sub-seed index 0. kExact, same as
// shot_noise_fixed_test.cpp (RPP's own noise RNG is itself the only source of variation, not
// float accumulation).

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

// Copied from node_shot_noise.h's private NOISE_FACTOR_RANGE (see file comment above).
constexpr float kNoiseFactorRangeStart = 0.f, kNoiseFactorRangeEnd = 100.f;
constexpr unsigned kSeedArg = 0;

class ShotNoiseTest : public SkipListTest<TestConfig> {};

TEST_P(ShotNoiseTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalShotNoise(ctx, input, /*is_output=*/true, /*noise_factor=*/nullptr,
                       static_cast<int>(kSeedArg));
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> noiseFactors = ReplicateUniformDrawArray<float>(
        kNoiseFactorRangeStart, kNoiseFactorRangeEnd, seq.next(), decoded.n);

    PinnedArray noiseFactorStorage(decoded.n * sizeof(float));
    auto* noiseFactor = reinterpret_cast<float*>(noiseFactorStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) noiseFactor[i] = noiseFactors[i];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_shot_noise(srcPtr, srcDesc, dstPtr, dstDesc, noiseFactor,
                                           kSeedArg, roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, ShotNoiseTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
