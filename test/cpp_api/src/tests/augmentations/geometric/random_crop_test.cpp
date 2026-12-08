/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// random_ops_option_a follow-on (port_crop_and_randomcrop plan): Option A for plain (non-Fixed)
// rocalRandomCrop.
//
// RandomCropNode constructs a RocalRandomCropParam(batch_size), whose base class CropParam
// builds x_drift_factor/y_drift_factor FIRST (base ctor runs before derived), then
// RocalRandomCropParam's own ctor builds area_factor/aspect_ratio (parameter_crop.h,
// parameter_random_crop.h) -- confirmed via both headers' constructors, not assumed:
//   CropParam(unsigned batch_size) : ... { x_drift_factor = default_x_drift_factor();
//                                           y_drift_factor = default_y_drift_factor(); }
//   RocalRandomCropParam(unsigned batch_size) : CropParam(batch_size) {
//       area_factor = default_area_factor(); aspect_ratio = default_aspect_ratio(); }
//   CROP_X_DRIFT_RANGE/CROP_Y_DRIFT_RANGE = {0.01, 0.99} (parameter_crop.h)
//   AREA_FACTOR_RANGE = {0.08, 0.99}, ASPECT_RATIO_RANGE = {0.7500, 1.333} (parameter_random_crop.h)
//
// -- sub-seed index 0 (x_drift_factor), 1 (y_drift_factor), 2 (area_factor), 3 (aspect_ratio).
// RandomCropNode::init(FloatParam*, FloatParam*, FloatParam*, FloatParam*, int) never calls
// set_random() (unlike CropNode's own FloatParam* overload) -- RocalRandomCropParam has no
// fixed/random branch to select, fill_crop_dims() below is unconditionally what update_array()
// runs.
//
// fill_crop_dims()'s full rejection-sampling algorithm (parameter_random_crop.cpp:48-98),
// replicated verbatim below, including its copy-paste quirk (lines 70-72: y_drift_factor is
// drawn TWICE, the first draw's value silently discarded -- faithfully reproduced here, bug and
// all, not "fixed"):
//   is_valid_crop(h, w) := h < roi.h && w < roi.w
//   up to 5 attempts, each:
//     area_factor.renew(); aspect_ratio.renew()
//     target_area = area_factor * roi.h * roi.w
//     crop_w = (size_t)sqrt(target_area * aspect_ratio)
//     crop_h = (size_t)sqrt(target_area / aspect_ratio)
//     if is_valid_crop(crop_h, crop_w):
//       x_drift_factor.renew()
//       y_drift_factor.renew()   <- discarded
//       y_drift_factor.renew()   <- the one actually used
//       x1 = (size_t)(x_drift * (roi.w - crop_w)); y1 = (size_t)(y_drift * (roi.h - crop_h))
//       break out of the attempt loop
//   if still not is_valid_crop after all 5 attempts (central-crop fallback, x_drift_factor/
//   y_drift_factor never drawn at all in this case):
//     in_ratio = roi.w / roi.h
//     in_ratio < ASPECT_RATIO_RANGE[0]: crop_w = roi.w; crop_h = crop_w / ASPECT_RATIO_RANGE[0]
//     in_ratio > ASPECT_RATIO_RANGE[1]: crop_h = roi.h; crop_w = crop_h * ASPECT_RATIO_RANGE[1]
//     else:                             crop_h = roi.h; crop_w = roi.w
//     x1 = (roi.w - crop_w) / 2; y1 = (roi.h - crop_h) / 2
//
// rocalRandomCrop's output tensor has the exact same not-resized-to-the-crop-box behavior as
// rocalCrop (see crop_test.cpp's header and ExtractTopLeft's comment in tensor_setup.hpp for the
// full citation trail) -- same ExtractTopLeft comparison needed here.
//
// n=1 batches, same rationale as crop_test.cpp (one crop box per comparison, CallRpp's
// scalar-ROI overload needs exactly one).
//
// skipDraws=2 for all four members, same reasoning as Crop/WarpAffine: RocalRandomCropParam
// does not override CropParam::create_array(), which (parameter_crop.cpp) only ever builds the
// *output* x1/y1/cropw/croph/x2/y2 vx_arrays -- never x_drift_factor/y_drift_factor/area_factor/
// aspect_ratio themselves -- so every one of those four members' .renew() always takes
// UniformRand<T>'s single-value renew_value() branch, both in the wasted global
// ParameterFactory::renew_parameters() sweep and in fill_crop_dims()'s own real call. Confirmed
// empirically below, same methodology as every other op in this body of work.
//
// At this harness's seed (kSeed=0), this test's computed box is genuinely correct (independently
// cross-checked, see skip_list.hpp's "RandomCropTest_host" entry) but reproducibly mismatches on
// HOST only -- a newly-discovered rocAL/RPP HOST-backend crop defect specific to RandomCropNode's
// *drawn* (not pinned/Fixed) parameter path, extensively isolated to rule out a harness bug (full
// writeup, including what was ruled out, in skip_list.hpp). Skip-listed below via SkipListTest;
// this file's own seeded-draw/skipDraws logic is correct and unaffected -- HIP matches exactly.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <algorithm>
#include <cmath>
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

// Copied from parameter_crop.h / parameter_random_crop.h's private RANGE constants (see file
// comment above).
constexpr float kDriftStart = 0.01f, kDriftEnd = 0.99f;
constexpr float kAreaStart = 0.08f, kAreaEnd = 0.99f;
constexpr float kAspectStart = 0.7500f, kAspectEnd = 1.333f;
// See file comment above: RandomCrop's own members need one extra skipped draw, same as
// Crop/WarpAffine.
constexpr int kRandomCropSkipDraws = kSkipDraws + 1;
constexpr int kNumAttempts = 5;  // fill_crop_dims()'s own hardcoded local, not the public API's
                                 // num_of_attempts argument (confirmed dead for this path).

class RandomCropTest : public SkipListTest<TestConfig> {};

TEST_P(RandomCropTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalRandomCrop(ctx, input, /*is_output=*/true, /*crop_area_factor=*/nullptr,
                        /*crop_aspect_ratio=*/nullptr, /*crop_pos_x=*/nullptr,
                        /*crop_pos_y=*/nullptr, /*num_of_attempts=*/20, ROCAL_NONE, ROCAL_UINT8);
    });

    // Construction order (see file comment above): x_drift_factor, y_drift_factor, area_factor,
    // aspect_ratio.
    SeededDrawSequence seq(kSeed);
    const int64_t xDriftSeed = seq.next();
    const int64_t yDriftSeed = seq.next();
    const int64_t areaSeed = seq.next();
    const int64_t aspectSeed = seq.next();

    SeededUniformStream<float> xDriftStream(kDriftStart, kDriftEnd, xDriftSeed,
                                            kRandomCropSkipDraws);
    SeededUniformStream<float> yDriftStream(kDriftStart, kDriftEnd, yDriftSeed,
                                            kRandomCropSkipDraws);
    SeededUniformStream<float> areaStream(kAreaStart, kAreaEnd, areaSeed, kRandomCropSkipDraws);
    SeededUniformStream<float> aspectStream(kAspectStart, kAspectEnd, aspectSeed,
                                            kRandomCropSkipDraws);

    unsigned cropW = 0, cropH = 0, x1 = 0, y1 = 0;
    bool validCrop = false;
    for (int attempt = 0; attempt < kNumAttempts; ++attempt) {
        const float areaFactor = areaStream.next();
        const float aspectRatio = aspectStream.next();
        // parameter_random_crop.cpp declares target_area as double, but its RHS
        // (crop_area_factor * in_roi.h * in_roi.w) is entirely float arithmetic (crop_area_factor
        // is float, in_roi.h/.w are unsigned -- no double operand anywhere in that expression),
        // only widened to double by the assignment itself -- matched verbatim here (computing in
        // double from the start, like decoded.h/decoded.w cast early, would round differently and
        // silently disagree with the real kernel at some crop sizes).
        const float targetAreaF = areaFactor * decoded.h * decoded.w;
        const double targetArea = targetAreaF;
        cropW = static_cast<unsigned>(std::sqrt(targetArea * aspectRatio));
        cropH = static_cast<unsigned>(std::sqrt(targetArea / aspectRatio));
        if (cropH < decoded.h && cropW < decoded.w) {
            const float xDrift = xDriftStream.next();
            yDriftStream.next();  // discarded -- the real code's own copy-paste quirk, see file
                                   // comment above.
            const float yDrift = yDriftStream.next();
            x1 = static_cast<unsigned>(xDrift * (decoded.w - cropW));
            y1 = static_cast<unsigned>(yDrift * (decoded.h - cropH));
            validCrop = true;
            break;
        }
    }
    if (!validCrop) {
        const float inRatio = static_cast<float>(decoded.w) / decoded.h;
        if (inRatio < kAspectStart) {
            cropW = decoded.w;
            cropH = static_cast<unsigned>(cropW / kAspectStart);
        } else if (inRatio > kAspectEnd) {
            cropH = decoded.h;
            cropW = static_cast<unsigned>(cropH * kAspectEnd);
        } else {
            cropH = decoded.h;
            cropW = decoded.w;
        }
        x1 = (decoded.w - cropW) / 2;
        y1 = (decoded.h - cropH) / 2;
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, cropH, cropW,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_crop(srcPtr, srcDesc, dstPtr, dstDesc, roi, roiType, h.handle(), backend);
        },
        /*roiX=*/static_cast<int>(x1), /*roiY=*/static_cast<int>(y1),
        /*roiW=*/static_cast<int>(cropW), /*roiH=*/static_cast<int>(cropH));

    // actual is padded to the full decode size -- see crop_test.cpp's header and
    // ExtractTopLeft's comment in tensor_setup.hpp.
    const HostTensor actualCrop = ExtractTopLeft(actual, cropH, cropW);
    EXPECT_TENSOR_NEAR(actualCrop.data.data(), expected.data(), actualCrop.n, actualCrop.h,
                       actualCrop.w, actualCrop.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, RandomCropTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray},
                                                          Size{1, 36, 48})),
                         config_param_name);

}  // namespace
