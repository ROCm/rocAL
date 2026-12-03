/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalPosterize.
// PosterizeNode declares exactly one ParameterVX<int> member (node_posterize.h/.cpp):
//
//   PosterizeNode::PosterizeNode(...) : Node(...), _num_bits(LEVEL_BITS_RANGE[0],
//   LEVEL_BITS_RANGE[1]) {}
//   constexpr static int LEVEL_BITS_RANGE[2] = {1, 8};
//
// -- this pipeline's only ParameterFactory consumer, sub-seed index 0. Bit-level truncation, no
// float math, so kExact applies (same as posterize_fixed_test.cpp).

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

// Copied from node_posterize.h's private LEVEL_BITS_RANGE (see file comment above).
constexpr int kLevelBitsRangeStart = 1, kLevelBitsRangeEnd = 8;

class PosterizeTest : public SkipListTest<TestConfig> {};

TEST_P(PosterizeTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalPosterize(ctx, input, /*is_output=*/true, /*num_bits=*/nullptr, ROCAL_NONE,
                       ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<int> numBitsVals = ReplicateUniformDrawArray<int>(
        kLevelBitsRangeStart, kLevelBitsRangeEnd, seq.next(), decoded.n);

    PinnedArray bitsStorage(decoded.n * sizeof(Rpp8u));
    auto* bits = reinterpret_cast<Rpp8u*>(bitsStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) bits[i] = static_cast<Rpp8u>(numBitsVals[i]);

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_posterize(srcPtr, srcDesc, dstPtr, dstDesc, bits, roi, roiType,
                                          h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, PosterizeTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
