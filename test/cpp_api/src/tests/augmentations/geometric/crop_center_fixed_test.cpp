/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 52
// ("Running rocalCropCenterFixed", legacy crop=224x224). Unlike rocalCropFixed, this op takes no
// position argument at all -- CropNode::init(crop_h, crop_w) (node_crop.cpp, "This init is used
// only for centre crop") unconditionally calls set_fixed_crop(0.5, 0.5), i.e. the SAME [0,1]
// anchor-fraction math CropMirrorNormalize uses, hardcoded to dead center.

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

struct CropCenterFixedParams {
    unsigned cropW, cropH;
    std::string name() const { return "c" + std::to_string(cropW) + "x" + std::to_string(cropH); }
};

using Param = WithParams<CropCenterFixedParams>;
class CropCenterFixedTest : public SkipListTest<Param> {};

TEST_P(CropCenterFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const CropCenterFixedParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalCropCenterFixed(ctx, input, op.cropW, op.cropH, /*crop_depth=*/1, /*is_output=*/true,
                             ROCAL_NONE, ROCAL_UINT8);
    });

    const int posX = (static_cast<int>(decoded.w) - static_cast<int>(op.cropW)) / 2;
    const int posY = (static_cast<int>(decoded.h) - static_cast<int>(op.cropH)) / 2;

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, op.cropH, op.cropW,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_crop(srcPtr, srcDesc, dstPtr, dstDesc, roi, roiType, h.handle(), backend);
        },
        /*roiX=*/posX, /*roiY=*/posY, /*roiW=*/static_cast<int>(op.cropW),
        /*roiH=*/static_cast<int>(op.cropH));

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, CropCenterFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<CropCenterFixedParams>{{24, 18}, {20, 16}})),
    op_config_name<CropCenterFixedParams>);

}  // namespace
