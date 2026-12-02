/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #10 of 10: the weather/noise category the legacy PNG-golden comparator
// auto-passed without actually checking (TESTING.md's audit). Ports the intent of
// unit_tests.cpp's case 42 ("Running rocalRainFixed").
//
// Known, documented risk (not yet resolved, unlike the other 9 ops in this slice): rppt_rain
// places raindrops using RNG state inside the RppHandle, and neither rocalRainFixed nor
// rppt_rain exposes an explicit seed parameter. If that RNG state is not deterministically
// re-initialized the same way by every rppCreate() / rocalCreate() call, rocAL's actual output
// and this oracle's expected output could legitimately diverge on drop placement even when both
// marshal every parameter correctly -- which this slice has no way to tell apart from a real
// marshalling bug by inspecting a mismatch alone. This is exactly the gap case 42 was chosen to
// surface, not a gap this test closes; if it proves flaky, follow-on work should either confirm
// the two RNG streams really are seeded identically, or lower rain_percentage enough that no
// drop lands in a position where interpolation-order differences matter, before loosening
// tolerance further.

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

struct RainParams {
    float percentage;
    int width, height;
    float slantAngle;
    float transparency;
    std::string name() const {
        return "p" + num_token(percentage) + "_w" + std::to_string(width) + "_h" +
               std::to_string(height);
    }
};

using Param = WithParams<RainParams>;
class RainFixedTest : public SkipListTest<Param> {};

TEST_P(RainFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const RainParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalRainFixed(ctx, input, /*is_output=*/true, op.percentage, op.width, op.height,
                       op.slantAngle, op.transparency, ROCAL_NONE, ROCAL_UINT8);
    });

    // rocalRainFixed's scalar `rain_transparency` maps to rppt_rain's per-image alpha tensor.
    PinnedArray alphaStorage(decoded.n * sizeof(float));
    auto* alpha = reinterpret_cast<float*>(alphaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) alpha[i] = op.transparency;

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_rain(srcPtr, srcDesc, dstPtr, dstDesc, op.percentage,
                             static_cast<Rpp32u>(op.width), static_cast<Rpp32u>(op.height),
                             op.slantAngle, alpha, roi, roiType, h.handle(), backend);
        });

    // See the file comment: unconfirmed RNG-seeding risk, so this uses a visibly wider tolerance
    // than the other 9 ops rather than kExact/kRoundingTolerance, with that looseness documented
    // here rather than silently baked into tolerance.hpp's shared defaults.
    constexpr Tolerance kRainTolerance{2.0, 0.01};
    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRainTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Effects, RainFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<RainParams>{{0.1f, 2, 8, 30.f, 0.5f}})),
    op_config_name<RainParams>);

}  // namespace
