/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 30
// ("Running rocalCropResizeFixed", legacy area=0.25, aspect_ratio=1.2, x_center_drift=0.6,
// y_center_drift=0.4, resize_w=width, resize_h=height -- i.e. this op crops a sub-region then
// resizes it BACK to the full decode size, unit_tests.cpp never overrides resize_w/resize_h for
// this case).
//
// CropResizeNode::init(area, aspect_ratio, x_center_drift, y_center_drift) (the overload
// rocalCropResizeFixed's four plain floats resolve to) wraps every one of those four floats in
// ParameterFactory::create_single_value_param -- a FIXED, non-random parameter, despite reusing
// RocalRandomCropParam's machinery (confirmed via node_crop_resize.cpp). fill_crop_dims()
// (parameter_random_crop.cpp) with these pinned inputs is therefore a deterministic closed-form
// computation, fully reverse-engineered here:
//   target_area = area * roi_h * roi_w
//   crop_w = (size_t)sqrt(target_area * aspect_ratio)        [[ truncating cast, like floor() ]]
//   crop_h = (size_t)sqrt(target_area / aspect_ratio)
//   (crop_h < roi_h && crop_w < roi_w, else central-crop fallback -- not hit at this slice's
//   fixed inputs/size)
//   x1 = (size_t)(x_center_drift * (roi_w - crop_w))
//   y1 = (size_t)(y_center_drift * (roi_h - crop_h))
// At this harness's 48x36 decode size: target_area=432, crop_w=22, crop_h=18 (valid, no
// fallback), x1=15, y1=7 -- computed once here as literals rather than re-deriving the formula
// at test time, since the fixture size is fixed throughout this slice.
//
// CropResizeNode::create_node() builds its crop region via CropNode's own crop-tensor plumbing,
// then resizes that cropped region to the output size with BILINEAR (`_interpolation_type = 1`
// member default, untouched by this init() overload) via vxExtRppResize -- the same crop-then-
// resize-no-mirror sequence rppt_resize_crop_mirror already fuses in one call (see
// resize_crop_mirror_fixed_test.cpp's identical reasoning for ResizeCropMirrorFixed), so this
// oracle reuses that same RPP function with every mirror flag 0 and CallRpp's ROI set to the
// computed crop window instead of a top-left-anchored one.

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

constexpr float kArea = 0.25f, kAspectRatio = 1.2f, kXDrift = 0.6f, kYDrift = 0.4f;
// Derived once for this slice's fixed 48x36 decode size -- see file comment above.
constexpr int kCropX1 = 15, kCropY1 = 7, kCropW = 22, kCropH = 18;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class CropResizeFixedTest : public SkipListTest<Param> {};

TEST_P(CropResizeFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);
    // unit_tests.cpp case 30 never overrides resize_w/resize_h for this case -- they default to
    // the decode width/height (see file comment above), so the output is the same size as the
    // input despite the crop in between.
    const unsigned destW = decoded.w, destH = decoded.h;

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalCropResizeFixed(ctx, input, destW, destH, /*is_output=*/true, kArea, kAspectRatio,
                             kXDrift, kYDrift);
    });

    PinnedArray mirrorStorage(decoded.n * sizeof(Rpp32u));
    auto* mirror = reinterpret_cast<Rpp32u*>(mirrorStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) mirror[i] = 0;

    PinnedArray imgSizesStorage(decoded.n * sizeof(RpptImagePatch));
    auto* imgSizes = reinterpret_cast<RpptImagePatchPtr>(imgSizesStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        imgSizes[i].width = destW;
        imgSizes[i].height = destH;
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, destH, destW,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_resize_crop_mirror(srcPtr, srcDesc, dstPtr, dstDesc, imgSizes, BILINEAR,
                                           mirror, roi, roiType, h.handle(), backend);
        },
        /*roiX=*/kCropX1, /*roiY=*/kCropY1, /*roiW=*/kCropW, /*roiH=*/kCropH);

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, CropResizeFixedTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
