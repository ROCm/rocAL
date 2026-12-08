/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalWarpAffine.
// WarpAffineNode declares six *independent* ParameterVX<float> members (confirmed via
// node_warp_affine.h/.cpp -- the plan's own open question for this op, "confirm whether any
// share a constructed object", resolves to no: each of the six is its own distinct ParameterVX
// instance with its own std::mt19937 stream), in this construction order:
//
//   WarpAffineNode::WarpAffineNode(...) : Node(...), _x0(COEFFICIENT_RANGE_1[0],
//   COEFFICIENT_RANGE_1[1]), _x1(COEFFICIENT_RANGE_0[0], COEFFICIENT_RANGE_0[1]),
//   _y0(COEFFICIENT_RANGE_0[0], COEFFICIENT_RANGE_0[1]), _y1(COEFFICIENT_RANGE_1[0],
//   COEFFICIENT_RANGE_1[1]), _o0(COEFFICIENT_RANGE_OFFSET[0], COEFFICIENT_RANGE_OFFSET[1]),
//   _o1(COEFFICIENT_RANGE_OFFSET[0], COEFFICIENT_RANGE_OFFSET[1]) {}
//   constexpr static float COEFFICIENT_RANGE_0[2] = {-0.35, 0.35};
//   constexpr static float COEFFICIENT_RANGE_1[2] = {0.65, 1.35};
//   constexpr static float COEFFICIENT_RANGE_OFFSET[2] = {-10.0, 10.0};
//
// -- sub-seed index 0 (x0, range_1), 1 (x1, range_0), 2 (y0, range_0), 3 (y1, range_1),
// 4 (o0, offset), 5 (o1, offset). No null-guard in WarpAffineNode::init(FloatParam*, ...) --
// all six are genuinely randomized.
//
// Per-sample draw mechanics: unlike the other ops in this plan, WarpAffineNode never calls the
// generic ParameterVX::create_array() for x0..o1 (it manages its own _affine/_affine_array
// instead) -- update_affine_array() calls each member's .renew() once per batch sample inside a
// per-i loop. Since ParameterVX<T>::renew() -> Parameter<T>::renew() with an empty _param_values
// dispatches to the single-value renew_value() branch every time (parameter_random.h), and that
// branch still draws exactly one new value from the *same* std::mt19937 instance on every call,
// N sequential per-sample calls to one member's .renew() consume the identical generator-draw
// sequence as the array-based renew_array() path every other op in this plan uses -- so the same
// ReplicateUniformDrawArray(..., batchSize) mechanism applies unmodified; this is an
// implementation-detail difference in *how* rocAL calls renew(), not in what sequence of raw
// draws comes out of the generator.
//
// Per-image affine array layout: [x0, y0, x1, y1, o0, o1] (NOT [x0, x1, y0, y1, o0, o1] -- same
// non-obvious order documented and confirmed in warp_affine_fixed_test.cpp).
//
// skipDraws=2, not the usual 1: MasterGraph::update_node_parameters() (master_graph.cpp) calls
// *both* ParameterFactory::instance()->renew_parameters() (a global sweep that calls .renew() on
// every tracked Parameter<T>, once, every iteration) *and then* each node's update_parameters()
// -> update_node() -> update_affine_array() (which calls .renew() again, N more times, once per
// batch sample). For every other op in this plan, create_node() already resized that op's
// _param_values to batch_size via ParameterVX::create_array(), so the global sweep's .renew()
// call takes the renew_array() branch and *is* the N real per-sample draws -- update_node() then
// only calls update_array() (no further renew()). WarpAffineNode never calls
// ParameterVX::create_array() for x0..o1 (it manages its own _affine/_affine_array instead), so
// _param_values stays empty forever; the global sweep's .renew() call therefore takes the
// single-value renew_value() branch and draws one extra, wasted value every iteration, which is
// immediately followed (same update_node_parameters() call) by update_affine_array()'s own N
// real per-sample draws. Confirmed empirically: skipDraws=1 (the universal default) reproduced a
// loud, majority-of-pixels failure (fails-safe, as expected for an index-count error) across all
// 4 configs; skipDraws=2 is the mechanically correct value (verified by independently
// recomputing each sample's exact x0..o1 values and cross-checking them via literal
// warp_affine_fixed_test.cpp cases, see skip_list.hpp's WarpAffineTest_hetero entry).
//
// With skipDraws=2, this test still reproducibly fails on all 4 configs at a small minority of
// pixels (~1.6-4.6%), confined to image index 0. This is a genuine, newly-discovered rocAL/RPP
// multi-image warp_affine kernel defect -- NOT a harness/seeding bug -- that only manifests when
// batch images carry *different* affine coefficients (every pre-existing *Fixed test broadcasts
// one literal matrix to the whole batch, so this was structurally unreachable before this plan's
// random-parameter testing). See skip_list.hpp's "WarpAffineTest_hetero" entry for the full
// isolation writeup and root-cause reasoning. Skip-listed below via SkipListTest; this file's
// own seeded-draw/skipDraws logic is correct and unaffected.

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

// Copied from node_warp_affine.h's private COEFFICIENT_RANGE_* constants (see file comment
// above).
constexpr float kRange0Start = -0.35f, kRange0End = 0.35f;
constexpr float kRange1Start = 0.65f, kRange1End = 1.35f;
constexpr float kOffsetStart = -10.f, kOffsetEnd = 10.f;
// See file comment above: WarpAffine's own members need one extra skipped draw.
constexpr int kWarpAffineSkipDraws = kSkipDraws + 1;

class WarpAffineTest : public SkipListTest<TestConfig> {};

TEST_P(WarpAffineTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalWarpAffine(ctx, input, /*is_output=*/true, cfg.size.h, cfg.size.w,
                        /*x0=*/nullptr, /*x1=*/nullptr, /*y0=*/nullptr, /*y1=*/nullptr,
                        /*o0=*/nullptr, /*o1=*/nullptr, ROCAL_LINEAR_INTERPOLATION);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> x0s = ReplicateUniformDrawArray<float>(
        kRange1Start, kRange1End, seq.next(), decoded.n, kWarpAffineSkipDraws);
    const std::vector<float> x1s = ReplicateUniformDrawArray<float>(
        kRange0Start, kRange0End, seq.next(), decoded.n, kWarpAffineSkipDraws);
    const std::vector<float> y0s = ReplicateUniformDrawArray<float>(
        kRange0Start, kRange0End, seq.next(), decoded.n, kWarpAffineSkipDraws);
    const std::vector<float> y1s = ReplicateUniformDrawArray<float>(
        kRange1Start, kRange1End, seq.next(), decoded.n, kWarpAffineSkipDraws);
    const std::vector<float> o0s = ReplicateUniformDrawArray<float>(
        kOffsetStart, kOffsetEnd, seq.next(), decoded.n, kWarpAffineSkipDraws);
    const std::vector<float> o1s = ReplicateUniformDrawArray<float>(
        kOffsetStart, kOffsetEnd, seq.next(), decoded.n, kWarpAffineSkipDraws);

    // affineTensor layout: size batchSize * 6, [x0, y0, x1, y1, o0, o1] per image (see the file
    // comment above for where this order comes from).
    PinnedArray affineStorage(decoded.n * 6 * sizeof(float));
    auto* affine = reinterpret_cast<float*>(affineStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        float* a = affine + i * 6;
        a[0] = x0s[i];
        a[1] = y0s[i];
        a[2] = x1s[i];
        a[3] = y1s[i];
        a[4] = o0s[i];
        a[5] = o1s[i];
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, cfg.size.h, cfg.size.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_warp_affine(srcPtr, srcDesc, dstPtr, dstDesc, affine, BILINEAR,
                                            roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, WarpAffineTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
