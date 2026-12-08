/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// test_coverage_for_3_non-rpp_ops plan: NormalDistribution is UniformDistribution's sibling --
// see uniform_distribution_test.cpp's header comment for the full shared design rationale
// (no rppt_* oracle, draws straight from a BatchRNG<std::mt19937> rather than ParameterVX<T>,
// output *is* the random value itself). This file mirrors that one exactly, swapping
// std::uniform_real_distribution for std::normal_distribution
// (NormalDistributionNode::update_param(), node_normal_distribution.cpp).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cstdint>
#include <vector>

#include "framework/config_param.hpp"
#include "framework/seeded_random.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"

namespace {
using namespace rocaltest;

constexpr float kMean = 2.0f, kStdDev = 1.5f;

// See uniform_distribution_test.cpp's kIdentityScalar comment for the full rationale: rocAL's
// rocalNormalDistribution also ignores its own `is_output` parameter (always
// create_internal_tensor(), never create_tensor(info, is_output)) -- so its draw can never itself
// be a graph output. Chaining through rocalTensorMulScalar(..., scalar=1.0f) anchors it into one,
// with no rounding since IEEE-754 float * 1.0 is always exact.
constexpr float kIdentityScalar = 1.0f;

class NormalDistributionTest : public SkipListTest<RppBackend> {};

TEST_P(NormalDistributionTest, MatchesSeededDraw) {
    const RppBackend backend = GetParam();
    const TestConfig cfg{backend, Color::RGB, kDefaultSize};  // color is irrelevant: the op
                                                              // never reads the decoded pixels.

    const ReductionTensor<float> actual =
        RunReductionOp<float>(cfg, [&](RocalContext ctx, RocalTensor input) {
            RocalTensor draw =
                rocalNormalDistribution(ctx, input, /*is_output=*/false, kMean, kStdDev);
            rocalTensorMulScalar(ctx, draw, /*is_output=*/true, kIdentityScalar, ROCAL_FP32);
        });
    ASSERT_EQ(actual.data.size(), cfg.size.n);

    // Same ordering argument as uniform_distribution_test.cpp: RocalPipeline's constructor
    // resets the seed sequence, and add_reader's plain reader consumes no seed slots, so this op
    // is the first (and only) consumer of get_seed_from_seedsequence() here -- index 0.
    const std::int64_t subSeed = SeededDrawSequence(kSeed).next();
    const std::vector<float> expected =
        ReplicateNormalDistributionBatch(kMean, kStdDev, subSeed, cfg.size.n);

    // EXPECT_FLOAT_EQ, not a strict byte-exact comparison -- see uniform_distribution_test.cpp's
    // identical comment for why (cross-translation-unit FMA/fp-contract rounding, confirmed
    // empirically on UniformDistribution's sibling test; applied here too for consistency even
    // though this op's own samples have so far always matched bit-exactly in testing).
    for (unsigned i = 0; i < cfg.size.n; ++i) EXPECT_FLOAT_EQ(actual.data[i], expected[i]) << "sample " << i;
}

INSTANTIATE_TEST_SUITE_P(Random_Distribution, NormalDistributionTest,
                         ::testing::ValuesIn(available_backends()),
                         [](const ::testing::TestParamInfo<RppBackend>& info) {
                             return backend_name(info.param);
                         });

// Seed-divergence sanity check -- see uniform_distribution_test.cpp's
// DifferentSeedProducesDifferentDraw for the full rationale (independent evidence the mechanism
// is seed-sensitive, not a restatement of the exact-match test's result).
TEST(NormalDistributionTest, DifferentSeedProducesDifferentDraw) {
    const TestConfig cfg{RPP_HOST_BACKEND, Color::RGB, kDefaultSize};

    RocalPipeline baseline(cfg);  // rocalSetSeed(kSeed) from the constructor.
    RocalTensor baselineDecoded = add_reader(baseline, cfg);
    RocalTensor baselineDraw = rocalNormalDistribution(baseline.ctx(), baselineDecoded,
                                                       /*is_output=*/false, kMean, kStdDev);
    rocalTensorMulScalar(baseline.ctx(), baselineDraw, /*is_output=*/true, kIdentityScalar,
                         ROCAL_FP32);
    baseline.check("rocalNormalDistribution/rocalTensorMulScalar");
    ASSERT_EQ(rocalVerify(baseline.ctx()), ROCAL_OK);
    ASSERT_EQ(rocalRun(baseline.ctx()), 0);
    const ReductionTensor<float> baselineOut = read_reduction_output<float>(baseline);

    RocalPipeline varied(cfg);
    rocalSetSeed(kSeed + 1);  // Overrides the constructor's default, before any node is built.
    RocalTensor variedDecoded = add_reader(varied, cfg);
    RocalTensor variedDraw = rocalNormalDistribution(varied.ctx(), variedDecoded,
                                                     /*is_output=*/false, kMean, kStdDev);
    rocalTensorMulScalar(varied.ctx(), variedDraw, /*is_output=*/true, kIdentityScalar,
                         ROCAL_FP32);
    varied.check("rocalNormalDistribution/rocalTensorMulScalar");
    ASSERT_EQ(rocalVerify(varied.ctx()), ROCAL_OK);
    ASSERT_EQ(rocalRun(varied.ctx()), 0);
    const ReductionTensor<float> variedOut = read_reduction_output<float>(varied);

    ASSERT_EQ(baselineOut.data.size(), variedOut.data.size());
    EXPECT_NE(baselineOut.data, variedOut.data)
        << "kSeed and kSeed+1 produced byte-identical output -- the seed is not actually "
           "influencing the draw";
}

}  // namespace
