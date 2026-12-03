/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 51
// ("Running rocalCropFixed", legacy values crop=224x224, pos=(0,0,0)).
//
// Convention check (the CropMirrorNormalize lesson, re-applied per op): rocalCropFixed's
// crop_pos_x/crop_pos_y are PLAIN PIXEL offsets here, NOT the [0,1] anchor fraction
// CropMirrorNormalize's start_x/start_y turned out to be -- confirmed from CropNode::init(crop_h,
// crop_w, x_drift, y_drift) (node_crop.cpp), which stores x_drift/y_drift straight into
// _crop_param->x1/y1, taking fill_crop_dims()'s `!_is_fixed_crop` branch (plain pixel clamp, no
// anchor multiply). crop_depth is a 3D-volume parameter outside this slice's 2D-only scope
// (rppt_crop itself takes no depth argument); passed through unused.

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

struct CropFixedParams {
    unsigned cropW, cropH;
    int posX, posY;
    std::string name() const {
        return "c" + std::to_string(cropW) + "x" + std::to_string(cropH) + "_at" +
              std::to_string(posX) + "_" + std::to_string(posY);
    }
};

using Param = WithParams<CropFixedParams>;
class CropFixedTest : public SkipListTest<Param> {};

TEST_P(CropFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const CropFixedParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalCropFixed(ctx, input, op.cropW, op.cropH, /*crop_depth=*/1, /*is_output=*/true,
                       static_cast<float>(op.posX), static_cast<float>(op.posY), /*crop_pos_z=*/0,
                       ROCAL_NONE, ROCAL_UINT8);
    });

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, op.cropH, op.cropW,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_crop(srcPtr, srcDesc, dstPtr, dstDesc, roi, roiType, h.handle(), backend);
        },
        /*roiX=*/op.posX, /*roiY=*/op.posY, /*roiW=*/static_cast<int>(op.cropW),
        /*roiH=*/static_cast<int>(op.cropH));

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, CropFixedTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<CropFixedParams>{{24, 18, 0, 0}, {20, 16, 5, 4}})),
    op_config_name<CropFixedParams>);

}  // namespace
