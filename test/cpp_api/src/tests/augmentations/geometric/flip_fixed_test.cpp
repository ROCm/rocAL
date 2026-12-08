/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 47
// ("Running rocalFlipFixed", legacy values horizontal=1, vertical=0). rocalFlipFixed's
// `depth_flag` (3D-volume flip) is left at its default 0 -- this slice is 2D-image-only
// throughout (tensor_setup.hpp's scope note), and rppt_flip itself takes no depth parameter.
// Pure index reordering, no interpolation or float math, so kExact applies.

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

struct FlipParams {
    int horizontal, vertical;
    std::string name() const {
        return "h" + std::to_string(horizontal) + "_v" + std::to_string(vertical);
    }
};

using Param = WithParams<FlipParams>;
class FlipFixedTest : public SkipListTest<Param> {};

TEST_P(FlipFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const FlipParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalFlipFixed(ctx, input, op.horizontal, op.vertical, /*is_output=*/true,
                       /*depth_flag=*/0, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray hStorage(decoded.n * sizeof(Rpp32u));
    PinnedArray vStorage(decoded.n * sizeof(Rpp32u));
    auto* horizontal = reinterpret_cast<Rpp32u*>(hStorage.data());
    auto* vertical = reinterpret_cast<Rpp32u*>(vStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        horizontal[i] = static_cast<Rpp32u>(op.horizontal);
        vertical[i] = static_cast<Rpp32u>(op.vertical);
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_flip(srcPtr, srcDesc, dstPtr, dstDesc, horizontal, vertical, roi,
                                     roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, FlipFixedTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<FlipParams>{{1, 0}, {0, 1}, {1, 1}, {0, 0}})),
    op_config_name<FlipParams>);

}  // namespace
