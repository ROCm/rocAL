/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #3 of 10: two-input marshalling. Ports the intent of unit_tests.cpp's case
// 36 ("Running rocalBlendFixed"), whose second input is itself a graph-internal
// (is_output=false) rotated copy of the decoded tensor (unit_tests.cpp line ~768:
// `output_1 = rocalRotate(handle, input, false)`), not a second file. Both pipelines below
// reproduce that same rotated-copy construction independently -- on the rocAL graph side as a
// second (non-output) node, and on the RPP oracle side as a second CallRpp pass -- so this is
// also, incidentally, a second exercise of the Rotate marshalling from rotate_fixed_test.cpp.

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

constexpr float kSecondInputRotationDegrees = 45.0f;

struct BlendParams {
    float ratio;
    std::string name() const { return "ratio" + num_token(ratio); }
};

using Param = WithParams<BlendParams>;
class BlendFixedTest : public SkipListTest<Param> {};

TEST_P(BlendFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const BlendParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        RocalTensor input2 =
            rocalRotateFixed(ctx, input, kSecondInputRotationDegrees, /*is_output=*/false);
        rocalBlendFixed(ctx, input, input2, op.ratio, /*is_output=*/true, ROCAL_NONE,
                        ROCAL_UINT8);
    });

    // Independently reproduce the rotated second input via the oracle, matching rotate_fixed_test
    // .cpp's own marshalling exactly (same angle -> same per-image angle tensor, no conversion).
    PinnedArray angleStorage(decoded.n * sizeof(float));
    auto* angle = reinterpret_cast<float*>(angleStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) angle[i] = kSecondInputRotationDegrees;

    const std::vector<std::uint8_t> rotated =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_rotate(srcPtr, srcDesc, dstPtr, dstDesc, angle, BILINEAR, roi,
                                       roiType, h.handle(), backend);
                });
    const HostTensor rotatedTensor{decoded.n, decoded.h, decoded.w, decoded.c, rotated};

    PinnedArray alphaStorage(decoded.n * sizeof(float));
    auto* blendAlpha = reinterpret_cast<float*>(alphaStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) blendAlpha[i] = op.ratio;

    const std::vector<std::uint8_t> expected = CallRpp2(
        cfg, decoded, rotatedTensor, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t src1Ptr, RppPtr_t src2Ptr,
            RpptDescPtr dstDesc, RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType,
            RppBackend backend) {
            return rppt_blend(src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, blendAlpha, roi,
                              roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, BlendFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<BlendParams>{{0.5f}, {0.25f}})),
    op_config_name<BlendParams>);

}  // namespace
