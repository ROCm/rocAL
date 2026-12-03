/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 5 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 99
// ("Running rocalJpegCompressionDistortionFixed", legacy quality=50). rppt_jpeg_compression_
// distortion takes no seed -- a deterministic JPEG encode/decode round-trip simulation, not
// RNG-based.
//
// Tolerance: simulating a real JPEG encode/decode round trip inside the kernel (DCT, quantize,
// dequantize, IDCT) is more numerically sensitive to the exact codepath/dispatch taken than
// this slice's other ops -- loosened per the plan's own note that this op "needs wide
// tolerance" -- so this uses a dedicated, wider Tolerance instead of kRoundingTolerance's one-
// LSB/0.1%-of-elements allowance.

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

constexpr int kQuality = 50;
// See file comment above: a real DCT/quantize/IDCT round trip, loosened on purpose.
constexpr Tolerance kJpegTolerance{8.0, 0.05};

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class JpegCompressionDistortionFixedTest : public SkipListTest<Param> {};

TEST_P(JpegCompressionDistortionFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalJpegCompressionDistortionFixed(ctx, input, kQuality, /*is_output=*/true);
    });

    PinnedArray qualityStorage(decoded.n * sizeof(Rpp32s));
    auto* quality = reinterpret_cast<Rpp32s*>(qualityStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) quality[i] = kQuality;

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

INSTANTIATE_TEST_SUITE_P(Image_Geometric, JpegCompressionDistortionFixedTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
