/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 66
// ("Running rocalGridMask", legacy tile_width=40, grid_ratio=0.6, grid_angle=0.5 radians,
// translate=(0,0)). tile_width=40 is larger than this slice's fixture images (36x48); kept
// anyway since it is the legacy op's own literal value and rppt_gridmask takes it as a plain
// scalar with no documented size restriction relative to the image -- if that combination
// behaves oddly, this test is exactly what would show it.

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

struct GridMaskParams {
    unsigned tileWidth;
    float gridRatio, gridAngle;
    unsigned translateX, translateY;
    std::string name() const {
        return "t" + std::to_string(tileWidth) + "_r" + num_token(gridRatio) + "_a" +
              num_token(gridAngle);
    }
};

using Param = WithParams<GridMaskParams>;
class GridMaskTest : public SkipListTest<Param> {};

TEST_P(GridMaskTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const GridMaskParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalGridMask(ctx, input, /*is_output=*/true, op.tileWidth, op.gridRatio, op.gridAngle,
                     op.translateX, op.translateY, ROCAL_NONE, ROCAL_UINT8);
    });

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_gridmask(srcPtr, srcDesc, dstPtr, dstDesc, op.tileWidth, op.gridRatio,
                                 op.gridAngle, RpptUintVector2D{op.translateX, op.translateY}, roi,
                                 roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Effects, GridMaskTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<GridMaskParams>{{40u, 0.6f, 0.5f, 0u, 0u}})),
    op_config_name<GridMaskParams>);

}  // namespace
