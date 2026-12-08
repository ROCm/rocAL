/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 75
// ("Running rocalPhase"). Known defect + fix (plan's "Already-known defects to carry forward"
// section, TESTING.md's Phase 0 audit): unit_tests.cpp's own construction builds the second
// input via rocalRotateFixed(angle=45, default BILINEAR interpolation), which hits RPP's own
// open RotateTest.Correctness/*_a45_BILINEAR defect. Applying the already-documented fix here
// rather than rediscovering the mismatch: use NEAREST_NEIGHBOR interpolation for the second
// input's rotate instead of BILINEAR, on both the actual (rocAL graph) and oracle (CallRpp2)
// sides, so Phase itself is exercised cleanly without inheriting Rotate's unrelated defect.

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

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class PhaseTest : public SkipListTest<Param> {};

TEST_P(PhaseTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        RocalTensor input2 = rocalRotateFixed(ctx, input, kSecondInputRotationDegrees,
                                              /*is_output=*/false, /*dest_width=*/0,
                                              /*dest_height=*/0,
                                              ROCAL_NEAREST_NEIGHBOR_INTERPOLATION);
        rocalPhase(ctx, input, input2, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray angleStorage(decoded.n * sizeof(float));
    auto* angle = reinterpret_cast<float*>(angleStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) angle[i] = kSecondInputRotationDegrees;

    const std::vector<std::uint8_t> rotated =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_rotate(srcPtr, srcDesc, dstPtr, dstDesc, angle, NEAREST_NEIGHBOR,
                                       roi, roiType, h.handle(), backend);
                });
    const HostTensor rotatedTensor{decoded.n, decoded.h, decoded.w, decoded.c, rotated};

    const std::vector<std::uint8_t> expected = CallRpp2(
        cfg, decoded, rotatedTensor, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t src1Ptr, RppPtr_t src2Ptr,
            RpptDescPtr dstDesc, RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType,
            RppBackend backend) {
            return rppt_phase(src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, roi, roiType,
                              h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Filter, PhaseTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
