/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalJitter.
// rocalJitter's `seed` argument is a plain `int` (default 0, not ParameterVX-backed) for RPP's
// own per-pixel-offset RNG -- passed through verbatim, same literal 0 as
// jitter_fixed_test.cpp's {3, 0} case, on both sides. Only `kernel_size` is randomized via
// ParameterFactory. JitterNode declares exactly one ParameterVX<int> member
// (node_jitter.h/.cpp):
//
//   JitterNode::JitterNode(...) : Node(...), _kernel_size(KERNEL_SIZE[0], KERNEL_SIZE[1]) {}
//   constexpr static int KERNEL_SIZE[2] = {2, 5};
//
// -- this pipeline's only ParameterFactory consumer, sub-seed index 0.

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

// Copied from node_jitter.h's private KERNEL_SIZE (see file comment above).
constexpr int kKernelSizeRangeStart = 2, kKernelSizeRangeEnd = 5;
constexpr int kSeedArg = 0;

class JitterTest : public SkipListTest<TestConfig> {};

TEST_P(JitterTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalJitter(ctx, input, /*is_output=*/true, /*kernel_size=*/nullptr, kSeedArg,
                   ROCAL_NONE, ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<int> kernelSizes = ReplicateUniformDrawArray<int>(
        kKernelSizeRangeStart, kKernelSizeRangeEnd, seq.next(), decoded.n);

    PinnedArray kernelSizeStorage(decoded.n * sizeof(Rpp32u));
    auto* kernelSize = reinterpret_cast<Rpp32u*>(kernelSizeStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) kernelSize[i] = static_cast<Rpp32u>(kernelSizes[i]);

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_jitter(srcPtr, srcDesc, dstPtr, dstDesc, kernelSize,
                               static_cast<Rpp32u>(kSeedArg), roi, roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, JitterTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
