/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalSnPNoise. SnPNoiseNode
// declares four ParameterVX<float> members, in this order (node_snp_noise.h/.cpp):
//
//   SnPNoiseNode::SnPNoiseNode(...) : Node(...), _noise_prob(NOISE_PROB_RANGE[0],
//   NOISE_PROB_RANGE[1]), _salt_prob(SALT_PROB_RANGE[0], SALT_PROB_RANGE[1]),
//   _salt_value(SALT_RANGE[0], SALT_RANGE[1]), _pepper_value(PEPPER_RANGE[0], PEPPER_RANGE[1])
//   {}
//   constexpr static float NOISE_PROB_RANGE[2] = {0.1, 1};
//   constexpr static float SALT_PROB_RANGE[2] = {0.1, 1};
//   constexpr static float SALT_RANGE[2] = {0.1, 1};
//   constexpr static float PEPPER_RANGE[2] = {0, 0.5};
//
// -- sub-seed index 0 (noise_prob), 1 (salt_prob), 2 (salt_value), 3 (pepper_value). No
// null-guard anywhere in SnPNoiseNode::init(FloatParam*, ...) -- all four are genuinely
// randomized. `seed` is a plain int member (not ParameterVX-backed), forwarded straight to
// rppt_salt_and_pepper_noise's own RNG -- literal 0, same as snp_noise_fixed_test.cpp's own
// default (rocalSnPNoise's own default is also 0). kExact, same as snp_noise_fixed_test.cpp.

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

// Copied from node_snp_noise.h's private *_RANGE constants (see file comment above).
constexpr float kNoiseProbRangeStart = 0.1f, kNoiseProbRangeEnd = 1.f;
constexpr float kSaltProbRangeStart = 0.1f, kSaltProbRangeEnd = 1.f;
constexpr float kSaltRangeStart = 0.1f, kSaltRangeEnd = 1.f;
constexpr float kPepperRangeStart = 0.f, kPepperRangeEnd = 0.5f;
constexpr unsigned kSeedArg = 0;

class SnPNoiseTest : public SkipListTest<TestConfig> {};

TEST_P(SnPNoiseTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalSnPNoise(ctx, input, /*is_output=*/true, /*noise_prob=*/nullptr,
                     /*salt_prob=*/nullptr, /*salt_val=*/nullptr, /*pepper_val=*/nullptr,
                     static_cast<int>(kSeedArg));
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> noiseProbs = ReplicateUniformDrawArray<float>(
        kNoiseProbRangeStart, kNoiseProbRangeEnd, seq.next(), decoded.n);
    const std::vector<float> saltProbs = ReplicateUniformDrawArray<float>(
        kSaltProbRangeStart, kSaltProbRangeEnd, seq.next(), decoded.n);
    const std::vector<float> saltVals =
        ReplicateUniformDrawArray<float>(kSaltRangeStart, kSaltRangeEnd, seq.next(), decoded.n);
    const std::vector<float> pepperVals = ReplicateUniformDrawArray<float>(
        kPepperRangeStart, kPepperRangeEnd, seq.next(), decoded.n);

    PinnedArray noiseProbStorage(decoded.n * sizeof(float));
    PinnedArray saltProbStorage(decoded.n * sizeof(float));
    PinnedArray saltValStorage(decoded.n * sizeof(float));
    PinnedArray pepperValStorage(decoded.n * sizeof(float));
    auto* noiseProb = reinterpret_cast<float*>(noiseProbStorage.data());
    auto* saltProb = reinterpret_cast<float*>(saltProbStorage.data());
    auto* saltVal = reinterpret_cast<float*>(saltValStorage.data());
    auto* pepperVal = reinterpret_cast<float*>(pepperValStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        noiseProb[i] = noiseProbs[i];
        saltProb[i] = saltProbs[i];
        saltVal[i] = saltVals[i];
        pepperVal[i] = pepperVals[i];
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_salt_and_pepper_noise(srcPtr, srcDesc, dstPtr, dstDesc, noiseProb,
                                                      saltProb, saltVal, pepperVal, kSeedArg, roi,
                                                      roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, SnPNoiseTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
