/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 60
// ("Running rocalROIResize", legacy dest=384x384, roi=416x416 -- note the legacy call's roi
// bigger than dest is unusual but not invalid; this test instead exercises roi smaller than the
// fixture, since a roi larger than the decode itself isn't a meaningful marshalling case on our
// tiny fixture images).
//
// Confirmed from source (rocal_api_augmentation.cpp's rocalROIResize wraps CropResizeNode's
// init(crop_h, crop_w, x_drift, y_drift, interp) overload, node_crop_resize.cpp): roi_pos_x/y are
// plain pixel offsets (RocalCropParam::x1/y1 direct, not an anchor fraction) describing the SOURCE
// region to resize from -- i.e. plain rppt_resize with that region as its ROI, not a fused
// crop+resize kernel.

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

struct ROIResizeParams {
    unsigned destW, destH, roiW, roiH;
    int roiPosX, roiPosY;
    std::string name() const {
        return "roi" + std::to_string(roiW) + "x" + std::to_string(roiH) + "_at" +
              std::to_string(roiPosX) + "_" + std::to_string(roiPosY) + "_to" +
              std::to_string(destW) + "x" + std::to_string(destH);
    }
};

using Param = WithParams<ROIResizeParams>;
class ROIResizeTest : public SkipListTest<Param> {};

TEST_P(ROIResizeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ROIResizeParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalROIResize(ctx, input, op.destW, op.destH, /*is_output=*/true, op.roiH, op.roiW,
                       static_cast<float>(op.roiPosX), static_cast<float>(op.roiPosY),
                       ROCAL_LINEAR_INTERPOLATION, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray imgSizesStorage(decoded.n * sizeof(RpptImagePatch));
    auto* imgSizes = reinterpret_cast<RpptImagePatchPtr>(imgSizesStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        imgSizes[i].width = op.destW;
        imgSizes[i].height = op.destH;
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, op.destH, op.destW,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_resize(srcPtr, srcDesc, dstPtr, dstDesc, imgSizes, BILINEAR, roi, roiType,
                               h.handle(), backend);
        },
        /*roiX=*/op.roiPosX, /*roiY=*/op.roiPosY, /*roiW=*/static_cast<int>(op.roiW),
        /*roiH=*/static_cast<int>(op.roiH));

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, ROIResizeTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<ROIResizeParams>{{72, 96, 24, 18, 4, 3}})),
    op_config_name<ROIResizeParams>);

}  // namespace
