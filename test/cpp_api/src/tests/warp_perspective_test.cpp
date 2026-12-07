/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 77
// ("Running rocalWarpPerspective", legacy 3x3 matrix {0.93,0.5,0,-0.5,0.93,0,0.005,0.005,1},
// ROCAL_LINEAR_INTERPOLATION). Known defect (plan's "Already-known defects to carry forward"
// section): "confirmed real mismatches on specific backend/color combos, not yet corroborated
// by RPP's own skip list -- expect to reproduce these and add tracked skip-list entries."
//
// node_warp_perspective.cpp's create_node() replicates a single 9-element matrix across the
// batch unchanged (WarpPerspectiveNode::init's `_perspective` straight into the per-sample
// array, no row/column reordering), matching rppt_warp_perspective's own
// `perspectiveTensor` (size batchSize * 9) layout directly.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <array>
#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

constexpr std::array<float, 9> kPerspective = {0.93f, 0.5f,   0.0f, -0.5f, 0.93f,
                                               0.0f,  0.005f, 0.005f, 1.0f};

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class WarpPerspectiveTest : public SkipListTest<Param> {};

TEST_P(WarpPerspectiveTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    std::vector<float> perspectiveVec(kPerspective.begin(), kPerspective.end());
    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalWarpPerspective(ctx, input, /*is_output=*/true, cfg.size.h, cfg.size.w,
                             perspectiveVec, ROCAL_LINEAR_INTERPOLATION, ROCAL_NONE,
                             ROCAL_UINT8);
    });

    PinnedArray perspectiveStorage(decoded.n * 9 * sizeof(float));
    auto* perspective = reinterpret_cast<float*>(perspectiveStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i)
        for (unsigned k = 0; k < 9; ++k) perspective[i * 9 + k] = kPerspective[k];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, cfg.size.h, cfg.size.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_warp_perspective(srcPtr, srcDesc, dstPtr, dstDesc, perspective,
                                                 BILINEAR, roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, WarpPerspectiveTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
