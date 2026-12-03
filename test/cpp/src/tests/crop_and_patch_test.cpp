/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 79
// ("Running rocalCropAndPatch"). Second input is a graph-internal (is_output=false) rotated copy
// of the decoded tensor (same construction as blend_fixed_test.cpp/magnitude_test.cpp). Output
// size matches the input (unlike Wave 2's crop ops): CropAndPatch pastes a crop_roi-sized region
// of input2 into a patch_roi-sized region of (a copy of) input1, so the oracle's roiTensorPtrDst
// is simply the full decoded frame -- the same full-frame ROI CallRpp2 already builds for its
// `roi` parameter.
//
// crop_roi/patch_roi convention check: node_crop_and_patch.cpp's create_node() passes
// _crop_roi_vec/_patch_roi_vec straight through as per-sample [x,y,w,h] int arrays (replicated
// across the batch here, matching unit_tests.cpp's own construction), with no fraction/anchor
// conversion -- plain pixel XYWH, matching RpptROI's xywhROI layout directly.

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

constexpr float kSecondInputRotationDegrees = 45.0f;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class CropAndPatchTest : public SkipListTest<Param> {};

TEST_P(CropAndPatchTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    // Matches unit_tests.cpp case 79's derivation exactly (width/height there is the decode
    // size, cfg.size.w/cfg.size.h here).
    const int roiW = std::max(1, static_cast<int>(cfg.size.w) / 4);
    const int roiH = std::max(1, static_cast<int>(cfg.size.h) / 4);
    const int cropX = std::max(0, static_cast<int>(cfg.size.w) / 8);
    const int cropY = std::max(0, static_cast<int>(cfg.size.h) / 8);
    const std::vector<int> cropRoiVec{cropX, cropY, roiW, roiH};
    const std::vector<int> patchRoiVec{0, 0, roiW, roiH};

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        RocalTensor input2 =
            rocalRotateFixed(ctx, input, kSecondInputRotationDegrees, /*is_output=*/false);
        std::vector<int> cropRoi = cropRoiVec;
        std::vector<int> patchRoi = patchRoiVec;
        rocalCropAndPatch(ctx, input, input2, /*is_output=*/true, cropRoi, patchRoi, ROCAL_NONE,
                          ROCAL_UINT8);
    });

    PinnedArray angleStorage(decoded.n * sizeof(float));
    auto* angle = reinterpret_cast<float*>(angleStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) angle[i] = kSecondInputRotationDegrees;

    const std::vector<std::uint8_t> rotated =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_rotate(srcPtr, srcDesc, dstPtr, dstDesc, angle, BILINEAR, roi,
                                       roiType, h.handle(), backend);
                });
    const HostTensor rotatedTensor{decoded.n, decoded.h, decoded.w, decoded.c, rotated};

    PinnedArray cropRoiStorage(decoded.n * sizeof(RpptROI));
    auto* cropRoi = reinterpret_cast<RpptROI*>(cropRoiStorage.data());
    PinnedArray patchRoiStorage(decoded.n * sizeof(RpptROI));
    auto* patchRoi = reinterpret_cast<RpptROI*>(patchRoiStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        cropRoi[i].xywhROI.xy.x = cropX;
        cropRoi[i].xywhROI.xy.y = cropY;
        cropRoi[i].xywhROI.roiWidth = roiW;
        cropRoi[i].xywhROI.roiHeight = roiH;

        patchRoi[i].xywhROI.xy.x = 0;
        patchRoi[i].xywhROI.xy.y = 0;
        patchRoi[i].xywhROI.roiWidth = roiW;
        patchRoi[i].xywhROI.roiHeight = roiH;
    }

    const std::vector<std::uint8_t> expected = CallRpp2(
        cfg, decoded, rotatedTensor, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t src1Ptr, RppPtr_t src2Ptr,
            RpptDescPtr dstDesc, RppPtr_t dstPtr, RpptROIPtr dstRoi, RpptRoiType roiType,
            RppBackend backend) {
            return rppt_crop_and_patch(src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, dstRoi,
                                       cropRoi, patchRoi, roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, CropAndPatchTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
