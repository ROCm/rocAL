/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 53
// ("Running rocalResizeCropMirrorFixed", legacy dest=400x400, crop=200x200, mirror=NULL).
// `mirror` is passed nullptr (no randomized RocalIntParam) to keep this deterministic, same
// design decision CropMirrorNormalizeTest already made.
//
// Crop-position convention: ResizeCropMirrorNode::init(crop_h, crop_w, mirror, interp)
// (node_resize_crop_mirror.cpp) sets _crop_param->x1 = _crop_param->y1 = 0 directly -- a
// top-left-anchored pixel crop of size crop_w x crop_h, THEN resized to dest_width x dest_height,
// THEN optionally mirrored. rppt_resize_crop_mirror fuses exactly this sequence in one call.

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

struct ResizeCropMirrorFixedParams {
    unsigned destW, destH, cropW, cropH;
    std::string name() const {
        return "crop" + std::to_string(cropW) + "x" + std::to_string(cropH) + "_to" +
              std::to_string(destW) + "x" + std::to_string(destH);
    }
};

using Param = WithParams<ResizeCropMirrorFixedParams>;
class ResizeCropMirrorFixedTest : public SkipListTest<Param> {};

TEST_P(ResizeCropMirrorFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ResizeCropMirrorFixedParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalResizeCropMirrorFixed(ctx, input, op.destW, op.destH, /*is_output=*/true, op.cropH,
                                   op.cropW, /*mirror=*/nullptr, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray mirrorStorage(decoded.n * sizeof(Rpp32u));
    auto* mirror = reinterpret_cast<Rpp32u*>(mirrorStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) mirror[i] = 0;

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
            return rppt_resize_crop_mirror(srcPtr, srcDesc, dstPtr, dstDesc, imgSizes, BILINEAR,
                                           mirror, roi, roiType, h.handle(), backend);
        },
        /*roiX=*/0, /*roiY=*/0, /*roiW=*/static_cast<int>(op.cropW),
        /*roiH=*/static_cast<int>(op.cropH));

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, ResizeCropMirrorFixedTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<ResizeCropMirrorFixedParams>{{72, 96, 24, 18}})),
    op_config_name<ResizeCropMirrorFixedParams>);

}  // namespace
