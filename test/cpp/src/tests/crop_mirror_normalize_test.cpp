/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #7 of 10: mean/std/layout/dtype marshalling, plus a non-full-frame ROI (the
// crop window itself is the ROI rppt_crop_mirror_normalize reads). Ports the intent of
// unit_tests.cpp's case 25 ("Running rocalCropMirrorNormalize").
//
// rocalCropMirrorNormalize's start_x/start_y are NOT pixel coordinates despite the API doc
// comment ("x-coordinate, start of the input tensor to be cropped"): confirmed from
// RocalCropParam::fill_crop_dims (parameter_rocal_crop.cpp)'s _is_fixed_crop branch, they are an
// anchor FRACTION in [0,1] of the available crop room, i.e. x1 = anchor_x * (srcW - cropW). This
// test's CropMirrorNormalizeParams::startX/startY are the pixel offsets the oracle's (CallRpp's)
// plain pixel-based RpptROI wants; see below where the rocAL call site converts them to the
// fraction rocalCropMirrorNormalize actually expects.
//
// Wave 2 (port_remaining_op_switch_cases plan) extension, folding in case 55
// ("rocalCropMirrorNormalizeFixed_center crop", legacy mean={128,128,128}, std={1.2,1.2,1.2}):
// the offset/multiplier derivation from (mean, std) is confirmed directly from
// node_crop_mirror_normalize.cpp's create_node() -- note its own local variable names are
// swapped from the conventional sense (its "offset_vec" holds 1/std, its "multiplier_vec" holds
// -mean/std) -- but the VALUES land in the same two rppt_crop_mirror_normalize argument slots
// this test already used for the degenerate mean=0/std=1 case, so widening to a real mean/std
// (and to a genuine center anchor, 0.5/0.5) needed no formula change, just confirmation.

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

struct CropMirrorNormalizeParams {
    unsigned cropHeight, cropWidth;
    float startX, startY;
    float mean, stdDev;  // uniform across channels; see node_crop_mirror_normalize.cpp's
                         // non-3-channel branch, which only ever reads mean[0]/std_dev[0] anyway.
    std::string name() const {
        return "crop" + std::to_string(cropWidth) + "x" + std::to_string(cropHeight) + "_at" +
               std::to_string(static_cast<int>(startX)) + "_" +
               std::to_string(static_cast<int>(startY)) + "_m" + num_token(mean) + "_s" +
               num_token(stdDev);
    }
};

using Param = WithParams<CropMirrorNormalizeParams>;
class CropMirrorNormalizeTest : public SkipListTest<Param> {};

TEST_P(CropMirrorNormalizeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const CropMirrorNormalizeParams op = GetParam().op;
    const unsigned channels = channels_of(cfg.color);

    const HostTensor decoded = DecodeFixture(cfg);

    std::vector<float> mean(channels, op.mean);
    std::vector<float> stdDev(channels, op.stdDev);

    // See the fixed-crop fraction note above: convert the pixel offset to the [0,1] anchor
    // fraction rocalCropMirrorNormalize's start_x/start_y actually consume.
    const float anchorX = op.startX / static_cast<float>(decoded.w - op.cropWidth);
    const float anchorY = op.startY / static_cast<float>(decoded.h - op.cropHeight);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalCropMirrorNormalize(ctx, input, op.cropHeight, op.cropWidth, anchorX, anchorY, mean,
                                 stdDev, /*is_output=*/true, /*mirror=*/nullptr, ROCAL_NONE,
                                 ROCAL_UINT8);
    });

    PinnedArray offsetStorage(decoded.n * channels * sizeof(float));
    PinnedArray multiplierStorage(decoded.n * channels * sizeof(float));
    PinnedArray mirrorStorage(decoded.n * sizeof(Rpp32u));
    auto* offset = reinterpret_cast<float*>(offsetStorage.data());
    auto* multiplier = reinterpret_cast<float*>(multiplierStorage.data());
    auto* mirror = reinterpret_cast<Rpp32u*>(mirrorStorage.data());
    for (unsigned i = 0; i < decoded.n * channels; ++i) {
        offset[i] = -mean[i % channels] / stdDev[i % channels];
        multiplier[i] = 1.f / stdDev[i % channels];
    }
    for (unsigned i = 0; i < decoded.n; ++i) mirror[i] = 0;

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, op.cropHeight, op.cropWidth,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_crop_mirror_normalize(srcPtr, srcDesc, dstPtr, dstDesc, offset,
                                              multiplier, mirror, roi, roiType, h.handle(),
                                              backend);
        },
        /*roiX=*/static_cast<int>(op.startX), /*roiY=*/static_cast<int>(op.startY),
        /*roiW=*/static_cast<int>(op.cropWidth), /*roiH=*/static_cast<int>(op.cropHeight));

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, CropMirrorNormalizeTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<CropMirrorNormalizeParams>{
            {18, 24, 6.f, 9.f, 0.f, 1.f},     // off-center crop, degenerate mean/std (original)
            {18, 24, 12.f, 9.f, 128.f, 1.2f}  // center crop (anchor 0.5/0.5), legacy case 55's
                                               // real mean/std
        })),
    op_config_name<CropMirrorNormalizeParams>);

}  // namespace
