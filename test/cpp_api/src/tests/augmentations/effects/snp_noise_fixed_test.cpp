/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 5 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 40
// ("Running rocalSnPNoiseFixed", legacy noise_prob=0.2, salt_prob=0.2, salt_val=0.2,
// pepper_val=0.5, seed=0).
//
// Seed convention: node_snp_noise.cpp forwards rocalSnPNoiseFixed's `seed` straight through as a
// single Rpp32u scalar to vxExtRppNoise -> rppt_salt_and_pepper_noise's own `seed` parameter (no
// per-sample RNG-state array, unlike some other RPP noise ops) -- since this oracle calls that
// exact same rppt_* function with the same seed, image shape, and ROI as the real rocAL graph
// does, the per-pixel RNG stream it derives internally from that seed is expected to line up
// bit-exactly, the same as every deterministic (non-noise) op in this slice.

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

constexpr float kNoiseProb = 0.2f, kSaltProb = 0.2f, kSaltVal = 0.2f, kPepperVal = 0.5f;
constexpr unsigned kSeed = 0;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class SnPNoiseFixedTest : public SkipListTest<Param> {};

TEST_P(SnPNoiseFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalSnPNoiseFixed(ctx, input, kNoiseProb, kSaltProb, kSaltVal, kPepperVal,
                           /*is_output=*/true, static_cast<int>(kSeed));
    });

    PinnedArray noiseProbStorage(decoded.n * sizeof(float));
    PinnedArray saltProbStorage(decoded.n * sizeof(float));
    PinnedArray saltValStorage(decoded.n * sizeof(float));
    PinnedArray pepperValStorage(decoded.n * sizeof(float));
    auto* noiseProb = reinterpret_cast<float*>(noiseProbStorage.data());
    auto* saltProb = reinterpret_cast<float*>(saltProbStorage.data());
    auto* saltVal = reinterpret_cast<float*>(saltValStorage.data());
    auto* pepperVal = reinterpret_cast<float*>(pepperValStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        noiseProb[i] = kNoiseProb;
        saltProb[i] = kSaltProb;
        saltVal[i] = kSaltVal;
        pepperVal[i] = kPepperVal;
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_salt_and_pepper_noise(srcPtr, srcDesc, dstPtr, dstDesc, noiseProb,
                                                      saltProb, saltVal, pepperVal, kSeed, roi,
                                                      roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, SnPNoiseFixedTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
