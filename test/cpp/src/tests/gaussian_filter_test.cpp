/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed) rocalGaussianFilter.
// kernel_size/border_type are plain scalar arguments in rocalGaussianFilter's signature (not
// ParameterVX-backed), so only stddev is randomized -- same literal kernel_size=3/REPLICATE as
// gaussian_filter_fixed_test.cpp's first case. GaussianFilterNode declares exactly one
// ParameterVX<float> member (node_gaussian_filter.h/.cpp):
//
//   GaussianFilterNode::GaussianFilterNode(...) : Node(...), _std_dev(STDDEV_RANGE[0],
//   STDDEV_RANGE[1]) {}
//   constexpr static float STDDEV_RANGE[2] = {0.01f, 64.0f};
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

// Copied from node_gaussian_filter.h's private STDDEV_RANGE (see file comment above).
constexpr float kStddevRangeStart = 0.01f, kStddevRangeEnd = 64.0f;
constexpr unsigned kKernelSize = 3;

class GaussianFilterTest : public SkipListTest<TestConfig> {};

TEST_P(GaussianFilterTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalGaussianFilter(ctx, input, /*is_output=*/true, /*stddev=*/nullptr, kKernelSize,
                            ROCAL_REPLICATE, ROCAL_NONE, ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<float> stddevs = ReplicateUniformDrawArray<float>(
        kStddevRangeStart, kStddevRangeEnd, seq.next(), decoded.n);

    PinnedArray stdDevStorage(decoded.n * sizeof(float));
    auto* stdDev = reinterpret_cast<float*>(stdDevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) stdDev[i] = stddevs[i];

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_gaussian_filter(srcPtr, srcDesc, dstPtr, dstDesc, stdDev, kKernelSize,
                                        RpptImageBorderType::REPLICATE, roi, roiType, h.handle(),
                                        backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Filter, GaussianFilterTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
