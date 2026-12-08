/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (random_ops_option_a plan): Option A for plain (non-Fixed)
// rocalJpegCompressionDistortion. JpegCompressionDistortionNode declares exactly one
// ParameterVX<int> member (node_jpeg_compression_distortion.h/.cpp):
//
//   JpegCompressionDistortionNode::JpegCompressionDistortionNode(...) : Node(...),
//   _quality(QUALITY_RANGE[0], QUALITY_RANGE[1]) {}
//   constexpr static int QUALITY_RANGE[2] = {0, 100};
//
// -- this pipeline's only ParameterFactory consumer, sub-seed index 0. Same wide tolerance as
// jpeg_compression_distortion_fixed_test.cpp (real DCT/quantize/IDCT round trip, dispatch-
// sensitive).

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

// Copied from node_jpeg_compression_distortion.h's private QUALITY_RANGE (see file comment
// above).
constexpr int kQualityRangeStart = 0, kQualityRangeEnd = 100;
// See jpeg_compression_distortion_fixed_test.cpp's file comment: loosened on purpose.
constexpr Tolerance kJpegTolerance{8.0, 0.05};

class JpegCompressionDistortionTest : public SkipListTest<TestConfig> {};

TEST_P(JpegCompressionDistortionTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalJpegCompressionDistortion(ctx, input, /*is_output=*/true, /*quality=*/nullptr);
    });

    SeededDrawSequence seq(kSeed);
    const std::vector<int> qualities = ReplicateUniformDrawArray<int>(
        kQualityRangeStart, kQualityRangeEnd, seq.next(), decoded.n);

    PinnedArray qualityStorage(decoded.n * sizeof(Rpp32s));
    auto* quality = reinterpret_cast<Rpp32s*>(qualityStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) quality[i] = qualities[i];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_jpeg_compression_distortion(srcPtr, srcDesc, dstPtr, dstDesc,
                                                            quality, roi, roiType, h.handle(),
                                                            backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kJpegTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, JpegCompressionDistortionTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
