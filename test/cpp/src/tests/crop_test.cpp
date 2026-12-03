/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// random_ops_option_a follow-on (port_crop_and_randomcrop plan): Option A for plain (non-Fixed)
// rocalCrop's FloatParam* overload.
//
// CropNode constructs a RocalCropParam(batch_size), whose base class CropParam builds
// x_drift_factor/y_drift_factor FIRST (base ctor runs before derived), then RocalCropParam's own
// ctor builds crop_height_factor/crop_width_factor (parameter_crop.h, parameter_rocal_crop.h) --
// confirmed via both headers' constructors, not assumed:
//   CropParam(unsigned batch_size) : ... { x_drift_factor = default_x_drift_factor();
//                                           y_drift_factor = default_y_drift_factor(); }
//   RocalCropParam(unsigned batch_size) : CropParam(batch_size) {
//       crop_height_factor = default_crop_height_factor();
//       crop_width_factor = default_crop_width_factor(); }
//   CROP_X_DRIFT_RANGE/CROP_Y_DRIFT_RANGE = {0.01, 0.99} (parameter_crop.h)
//   CROP_HEIGHT_FACTOR_RANGE/CROP_WIDTH_FACTOR_RANGE = {0.55, 0.95} (parameter_rocal_crop.h)
//
// -- sub-seed index 0 (x_drift_factor), 1 (y_drift_factor), 2 (crop_height_factor),
// 3 (crop_width_factor). No null-guard in CropNode::init(FloatParam*, ...) -- all four are
// genuinely randomized when every FloatParam* argument is nullptr (this call's own
// set_random() marks RocalCropParam's `_random` branch of fill_crop_dims() active).
//
// Per-sample formula (parameter_rocal_crop.cpp's `_random` branch of fill_crop_dims(), reversed
// here verbatim, no rejection sampling -- unlike RandomCrop/random_crop_test.cpp):
//   crop_w = (size_t)(crop_width_factor * roi.w)
//   crop_h = (size_t)(crop_height_factor * roi.h)
//   x1 = (size_t)(x_drift * (roi.w - crop_w))
//   y1 = (size_t)(y_drift * (roi.h - crop_h))
// fill_crop_dims() also clamps x1/y1 to >=0 and x2=x1+crop_w/y2=y1+crop_h to <=roi.w/roi.h, but
// given x_drift's range tops out at 0.99 (strictly < 1), x1 + crop_w < roi.w always holds, so
// those clamps never actually trigger at these RANGE bounds -- not replicated here since it would
// never fire, same reasoning CropResizeFixedTest's own header comment applies for its fixed
// inputs.
//
// n=1 batches throughout (not this slice's usual kDefaultSize n=2): crop_width_factor/
// crop_height_factor are drawn once per image (the for-loop in fill_crop_dims() calls .renew()
// on each per img_idx), so a real n=2 batch would need two DIFFERENT, independently-sized crop
// boxes in one comparison -- CallRpp's existing roiX/roiY/roiW/roiH overload (and its single
// dstH/dstW) only supports one shared region for the whole batch. n=1 sidesteps that: there is
// exactly one crop box, so the existing scalar oracle call works unchanged (see
// port_crop_and_randomcrop plan's "avoid new framework complexity via n=1 batches" section).
//
// rocalCrop's (non-Fixed) output tensor is NOT resized to the computed crop box -- its
// output_info is copied straight from the input's, unlike rocalCropFixed/rocalCropResizeFixed
// (rocal_api_augmentation.cpp) -- so `actual`'s HostTensor comes back padded to the full decode
// size, with only its top-left [cropH, cropW] sub-rectangle holding the real crop result (see
// ExtractTopLeft's comment in tensor_setup.hpp for the full citation trail).
//
// skipDraws=2, not the usual 1: same reasoning as WarpAffine (warp_affine_test.cpp) --
// CropParam::create_array() (parameter_crop.cpp) only builds its own x1/y1/cropw/croph/x2/y2 vx
// arrays, never calling ParameterVX::create_array() on x_drift_factor/y_drift_factor/
// crop_height_factor/crop_width_factor themselves, so each member's _param_values stays empty
// and .renew() always takes the single-value renew_value() branch -- both in the global
// ParameterFactory::renew_parameters() sweep (one wasted draw) and in fill_crop_dims()'s own
// explicit call (the real one). Confirmed empirically below, same methodology as every other op
// in this body of work.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <algorithm>
#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/seeded_random.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

// Copied from parameter_crop.h / parameter_rocal_crop.h's private RANGE constants (see file
// comment above).
constexpr float kDriftStart = 0.01f, kDriftEnd = 0.99f;
constexpr float kFactorStart = 0.55f, kFactorEnd = 0.95f;
// See file comment above: Crop's own members need one extra skipped draw, same as WarpAffine.
constexpr int kCropSkipDraws = kSkipDraws + 1;

class CropTest : public SkipListTest<TestConfig> {};

TEST_P(CropTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalCrop(ctx, input, /*is_output=*/true, /*crop_width=*/nullptr,
                 /*crop_height=*/nullptr, /*crop_depth=*/nullptr, /*crop_pos_x=*/nullptr,
                 /*crop_pos_y=*/nullptr, /*crop_pos_z=*/nullptr, ROCAL_NONE, ROCAL_UINT8);
    });

    SeededDrawSequence seq(kSeed);
    const float xDrift = ReplicateUniformDraw<float>(kDriftStart, kDriftEnd, seq.next(),
                                                      kCropSkipDraws);
    const float yDrift = ReplicateUniformDraw<float>(kDriftStart, kDriftEnd, seq.next(),
                                                      kCropSkipDraws);
    const float heightFactor = ReplicateUniformDraw<float>(kFactorStart, kFactorEnd, seq.next(),
                                                            kCropSkipDraws);
    const float widthFactor = ReplicateUniformDraw<float>(kFactorStart, kFactorEnd, seq.next(),
                                                           kCropSkipDraws);

    const unsigned cropW = static_cast<unsigned>(widthFactor * decoded.w);
    const unsigned cropH = static_cast<unsigned>(heightFactor * decoded.h);
    const unsigned x1 = static_cast<unsigned>(xDrift * (decoded.w - cropW));
    const unsigned y1 = static_cast<unsigned>(yDrift * (decoded.h - cropH));

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, cropH, cropW,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_crop(srcPtr, srcDesc, dstPtr, dstDesc, roi, roiType, h.handle(), backend);
        },
        /*roiX=*/static_cast<int>(x1), /*roiY=*/static_cast<int>(y1),
        /*roiW=*/static_cast<int>(cropW), /*roiH=*/static_cast<int>(cropH));

    // actual is padded to the full decode size (see ExtractTopLeft's comment in
    // tensor_setup.hpp) -- only its top-left [cropH, cropW] sub-rectangle is the real crop
    // result, which is what `expected` (sized exactly cropH x cropW, no padding) holds.
    const HostTensor actualCrop = ExtractTopLeft(actual, cropH, cropW);
    EXPECT_TENSOR_NEAR(actualCrop.data.data(), expected.data(), actualCrop.n, actualCrop.h,
                       actualCrop.w, actualCrop.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, CropTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray},
                                                          Size{1, 36, 48})),
                         config_param_name);

}  // namespace

