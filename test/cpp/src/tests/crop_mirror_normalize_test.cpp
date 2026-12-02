/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #7 of 10: mean/std/layout/dtype marshalling, plus a non-full-frame ROI (the
// crop window itself is the ROI rppt_crop_mirror_normalize reads). Ports the intent of
// unit_tests.cpp's case 25 ("Running rocalCropMirrorNormalize").
//
// Scope-narrowing simplification (see TESTING.md): mean=0, std=1 for every channel. rocAL's API
// only takes mean/std, not RPP's own offsetTensor/multiplierTensor directly, and the exact
// derivation RocalCropMirrorNormalizeNode uses to turn (mean, std) into those two is an open risk
// not yet confirmed from source. With mean=0/std=1 every plausible derivation collapses to
// offset=0, multiplier=1, so this test still exercises the crop-region and dtype/layout
// marshalling the op was chosen for without depending on that unconfirmed formula. Widening this
// grid to nonzero mean/std, after reading RocalCropMirrorNormalizeNode's source to confirm the
// derivation, is explicit follow-on work.
//
// Per the plan's design decision, `mirror` is passed NULL (no randomized RocalIntParam) to keep
// this deterministic.
//
// rocalCropMirrorNormalize's start_x/start_y are NOT pixel coordinates despite the API doc
// comment ("x-coordinate, start of the input tensor to be cropped"): confirmed from
// RocalCropParam::fill_crop_dims (parameter_rocal_crop.cpp)'s _is_fixed_crop branch, they are an
// anchor FRACTION in [0,1] of the available crop room, i.e. x1 = anchor_x * (srcW - cropW). This
// test's CropMirrorNormalizeParams::startX/startY are the pixel offsets the oracle's (CallRpp's)
// plain pixel-based RpptROI wants; see below where the rocAL call site converts them to the
// fraction rocalCropMirrorNormalize actually expects.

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
    std::string name() const {
        return "crop" + std::to_string(cropWidth) + "x" + std::to_string(cropHeight) + "_at" +
               std::to_string(static_cast<int>(startX)) + "_" +
               std::to_string(static_cast<int>(startY));
    }
};

using Param = WithParams<CropMirrorNormalizeParams>;
class CropMirrorNormalizeTest : public SkipListTest<Param> {};

TEST_P(CropMirrorNormalizeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const CropMirrorNormalizeParams op = GetParam().op;
    const unsigned channels = channels_of(cfg.color);

    const HostTensor decoded = DecodeFixture(cfg);

    std::vector<float> mean(channels, 0.f);
    std::vector<float> stdDev(channels, 1.f);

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
        offset[i] = -mean[i % channels] / stdDev[i % channels];  // = 0 given mean=0, std=1
        multiplier[i] = 1.f / stdDev[i % channels];              // = 1 given std=1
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
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<CropMirrorNormalizeParams>{{18, 24, 6.f, 9.f}})),
    op_config_name<CropMirrorNormalizeParams>);

}  // namespace
