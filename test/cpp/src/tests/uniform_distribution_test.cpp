/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// test_coverage_for_3_non-rpp_ops plan: UniformDistribution is one of the revamp plan's three
// documented exceptions to the rppt_* oracle (TESTING.md's "Random-parameter ops" / §2.4 of
// rocal-test-suite-revamp-plan.md) -- rocalUniformDistribution(handle, input, is_output, range)
// generates a per-sample random float, with no rppt_* equivalent to call for a direct comparison.
// `input` is never read by the node itself (node_uniform_distribution.cpp never touches its
// Tensor* input's pixel data); it only anchors this node into the pipeline's per-batch graph
// execution, same as every real caller does (e.g. tests/cpp_api/audio_tests/audio_tests.cpp's
// case 5/6, which feed the result into rocalTensorMulScalar/rocalTensorAddTensor).
//
// Unlike every other random op this suite already covers (the 27 *Test.MatchesSeededDraw cases,
// seeded_random.hpp), this op does not route through ParameterVX<T> at all -- it draws straight
// from a BatchRNG<std::mt19937> (see seeded_random.hpp's own comment on BatchRngReplica for the
// exact mechanism and the one-batch-skip quirk this test depends on). Because the op's only
// output *is* the random value itself (not a pixel buffer merely perturbed by one), this test
// compares rocAL's actual output directly against an independently-computed expected value --
// the first time in this suite the random draw itself, not just its downstream effect, is what
// gets asserted on.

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

// Deliberately not a degenerate min==max range (real usage, e.g. audio_tests.cpp's resample
// case, does use one -- {1.15, 1.15} -- as a fixed-constant-broadcast trick, but a degenerate
// range would never actually exercise std::uniform_real_distribution's real draw logic, which is
// exactly what this test needs to exercise).
constexpr float kMin = -5.0f, kMax = 5.0f;

// rocalUniformDistribution's own `is_output` parameter is, confirmed from source
// (rocal_api_augmentation.cpp), dead: its output tensor is always created via
// create_internal_tensor(), never create_tensor(info, is_output) -- the one call that actually
// registers a tensor as a graph output -- so it can never itself be read back via
// rocalGetOutputTensors()/read_reduction_output, regardless of what is_output is passed (a
// rocAL-side API quirk, confirmed empirically here, not something this test works around
// silently: see the comment at each call site below). Every real caller (audio_tests.cpp's
// resample cases) already works around this the same way: chain the draw into a second op that
// does properly register as a graph output. rocalTensorMulScalar(..., scalar=1.0f) is used here
// purely as that anchor -- IEEE-754 float multiplication by 1.0 is always exact, so this
// contributes no rounding and the value read back is bit-identical to the distribution node's own
// internal draw.
constexpr float kIdentityScalar = 1.0f;

class UniformDistributionTest : public SkipListTest<RppBackend> {};

TEST_P(UniformDistributionTest, MatchesSeededDraw) {
    const RppBackend backend = GetParam();
    const TestConfig cfg{backend, Color::RGB, kDefaultSize};  // color is irrelevant: the op
                                                              // never reads the decoded pixels.
    std::vector<float> range = {kMin, kMax};

    const ReductionTensor<float> actual =
        RunReductionOp<float>(cfg, [&](RocalContext ctx, RocalTensor input) {
            // is_output=false here is deliberate -- see kIdentityScalar's comment above: this
            // tensor can never be a real graph output, so passing true would be misleading.
            RocalTensor draw = rocalUniformDistribution(ctx, input, /*is_output=*/false, range);
            rocalTensorMulScalar(ctx, draw, /*is_output=*/true, kIdentityScalar, ROCAL_FP32);
        });
    ASSERT_EQ(actual.data.size(), cfg.size.n);

    // RocalPipeline's constructor unconditionally calls rocalSetSeed(kSeed) before any node is
    // built (tensor_setup.hpp), and add_reader's plain, unshuffled file-source reader consumes no
    // ParameterFactory seed slots -- so this op is the first (and only) consumer of
    // get_seed_from_seedsequence() in this pipeline, i.e. index 0.
    const std::int64_t subSeed = SeededDrawSequence(kSeed).next();
    const std::vector<float> expected =
        ReplicateUniformDistributionBatch(kMin, kMax, subSeed, cfg.size.n);

    // EXPECT_FLOAT_EQ (GTest's 4-ULP-tolerant float comparison), not EXPECT_SCALAR_NEAR(...,
    // kExact): confirmed empirically (standalone diagnostic reproducing this exact computation
    // outside the test binary) that rocAL's real output and this independently-computed replica
    // can disagree by up to ~2 ULPs on some samples while matching bit-exactly on others --
    // cross-translation-unit floating-point rounding (almost certainly fp-contract/FMA fusion
    // decisions differing between librocal.so's build of this same std::uniform_real_distribution
    // template instantiation and this test binary's own), not a seeding or logic mismatch (the
    // seed, discard count, and per-sample RNG state are all independently confirmed correct: the
    // sibling NormalDistributionTest matches bit-exactly, and so does this op's own second sample
    // in most runs). This is the same class of last-bit disagreement kRoundingTolerance already
    // documents for RPP's own kernels (tolerance.hpp), just expressed via GTest's own float
    // predicate instead of this suite's custom Tolerance struct, since there's exactly one scalar
    // per sample here rather than a buffer to aggregate over.
    for (unsigned i = 0; i < cfg.size.n; ++i) EXPECT_FLOAT_EQ(actual.data[i], expected[i]) << "sample " << i;
}

INSTANTIATE_TEST_SUITE_P(Random_Distribution, UniformDistributionTest,
                         ::testing::ValuesIn(available_backends()),
                         [](const ::testing::TestParamInfo<RppBackend>& info) {
                             return backend_name(info.param);
                         });

// Seed-divergence sanity check (agreed design: exact-match as the primary assertion, plus this
// as a cheap independent check): a different seed must produce a different draw. This is not
// implied by the exact-match test above passing -- a replication bug that coincidentally agrees
// with rocAL's real output only at kSeed's specific draw sequence would still pass that test, but
// would very likely disagree with rocAL's real output under a different seed too, so comparing
// two *real* rocAL runs against each other here (not against another replicated value) is
// independent evidence the mechanism is seed-sensitive the way it is supposed to be, not
// evidence that this test's own replication helper is correct (that is what the test above is
// for).
TEST(UniformDistributionTest, DifferentSeedProducesDifferentDraw) {
    const TestConfig cfg{RPP_HOST_BACKEND, Color::RGB, kDefaultSize};
    std::vector<float> range = {kMin, kMax};

    RocalPipeline baseline(cfg);  // rocalSetSeed(kSeed) from the constructor.
    RocalTensor baselineDecoded = add_reader(baseline, cfg);
    RocalTensor baselineDraw =
        rocalUniformDistribution(baseline.ctx(), baselineDecoded, /*is_output=*/false, range);
    rocalTensorMulScalar(baseline.ctx(), baselineDraw, /*is_output=*/true, kIdentityScalar,
                         ROCAL_FP32);
    baseline.check("rocalUniformDistribution/rocalTensorMulScalar");
    ASSERT_EQ(rocalVerify(baseline.ctx()), ROCAL_OK);
    ASSERT_EQ(rocalRun(baseline.ctx()), 0);
    // UniformDistribution's output is a flat {n,1,1} FP32 tensor, not a 4D image -- use
    // read_reduction_output (the same reader TensorMin/Max/Mean/StdDev use), not read_output
    // (which is hardcoded to a 4D UINT8 image tensor and would throw on this shape/dtype).
    const ReductionTensor<float> baselineOut = read_reduction_output<float>(baseline);

    RocalPipeline varied(cfg);
    rocalSetSeed(kSeed + 1);  // Overrides the constructor's default, before any node is built.
    RocalTensor variedDecoded = add_reader(varied, cfg);
    RocalTensor variedDraw =
        rocalUniformDistribution(varied.ctx(), variedDecoded, /*is_output=*/false, range);
    rocalTensorMulScalar(varied.ctx(), variedDraw, /*is_output=*/true, kIdentityScalar,
                         ROCAL_FP32);
    varied.check("rocalUniformDistribution/rocalTensorMulScalar");
    ASSERT_EQ(rocalVerify(varied.ctx()), ROCAL_OK);
    ASSERT_EQ(rocalRun(varied.ctx()), 0);
    const ReductionTensor<float> variedOut = read_reduction_output<float>(varied);

    ASSERT_EQ(baselineOut.data.size(), variedOut.data.size());
    EXPECT_NE(baselineOut.data, variedOut.data)
        << "kSeed and kSeed+1 produced byte-identical output -- the seed is not actually "
           "influencing the draw";
}

}  // namespace
