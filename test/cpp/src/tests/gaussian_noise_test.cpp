/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalGaussianNoise.
// GaussianNoiseNode declares three ParameterVX members, in this order
// (node_gaussian_noise.h/.cpp):
//
//   GaussianNoiseNode::GaussianNoiseNode(...) : Node(...), _mean(MEAN_RANGE[0], MEAN_RANGE[1]),
//   _stddev(STDDEV_RANGE[0], STDDEV_RANGE[1]),
//   _conditional_execution(CONDITIONAL_EXECUTION_RANGE[0], CONDITIONAL_EXECUTION_RANGE[1]) {}
//   constexpr static float MEAN_RANGE[2] = {0.0, 1.0};
//   constexpr static float STDDEV_RANGE[2] = {0.0, 1.0};
//   constexpr static int CONDITIONAL_EXECUTION_RANGE[2] = {0, 1};
//
// -- sub-seed index 0 (mean), index 1 (stddev), index 2 (conditional_execution, drawn then
// discarded -- same null-guard-overrides-to-1 pattern as BrightnessNode, see brightness_test
// .cpp's file comment for the exact mechanism). `seed` is a plain int member (not
// ParameterVX-backed), passed straight to rppt_gaussian_noise's own RNG -- literal 0, same as
// gaussian_noise_fixed_test.cpp's own default (rocalGaussianNoise's own default is also 0).
// kExact, same as gaussian_noise_fixed_test.cpp (this installed RPP version's
// rppt_gaussian_noise signature has no conditional-execution array parameter at all, confirmed
// in that file's own comment -- so conditional_execution is unused dead code at this version
// regardless of its drawn-and-discarded value, same as the Fixed test's own treatment).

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

// Copied from node_gaussian_noise.h's private MEAN_RANGE/STDDEV_RANGE (see file comment above).
constexpr float kMeanRangeStart = 0.f, kMeanRangeEnd = 1.f;
constexpr float kStddevRangeStart = 0.f, kStddevRangeEnd = 1.f;
constexpr unsigned kSeedArg = 0;

class GaussianNoiseTest : public SkipListTest<TestConfig> {};

TEST_P(GaussianNoiseTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalGaussianNoise(ctx, input, /*is_output=*/true, /*mean=*/nullptr, /*stddev=*/nullptr,
                           static_cast<int>(kSeedArg), /*conditional_execution=*/nullptr);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> means =
        ReplicateUniformDrawArray<float>(kMeanRangeStart, kMeanRangeEnd, seq.next(), decoded.n);
    const std::vector<float> stddevs = ReplicateUniformDrawArray<float>(
        kStddevRangeStart, kStddevRangeEnd, seq.next(), decoded.n);
    seq.next();  // conditional_execution: drawn then discarded -- see file comment above.

    PinnedArray meanStorage(decoded.n * sizeof(float));
    PinnedArray stdDevStorage(decoded.n * sizeof(float));
    auto* mean = reinterpret_cast<float*>(meanStorage.data());
    auto* stdDev = reinterpret_cast<float*>(stdDevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        mean[i] = means[i];
        stdDev[i] = stddevs[i];
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_gaussian_noise(srcPtr, srcDesc, dstPtr, dstDesc, mean, stdDev,
                                               kSeedArg, roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, GaussianNoiseTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
