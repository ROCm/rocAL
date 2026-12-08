/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 2 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 56
// ("Running Resize Mirror Normalize", legacy dest=400x400, mean/std={128,128,128}/{1.2,1.2,1.2},
// mirror=NULL). `mirror` is nullptr (deterministic, same design decision as every other Fixed-ish
// op in this slice). Unlike CropMirrorNormalize, ResizeMirrorNormalizeNode
// (node_resize_mirror_normalize.cpp's create_node()) passes mean/std straight through to
// vxExtRppResizeMirrorNormalize with NO offset/multiplier conversion -- confirmed from source, not
// assumed from the similar-sounding name -- matching rppt_resize_mirror_normalize's own
// meanTensor/stdDevTensor parameters directly.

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

struct ResizeMirrorNormalizeParams {
    unsigned destW, destH;
    float mean, stdDev;
    std::string name() const {
        return "to" + std::to_string(destW) + "x" + std::to_string(destH) + "_m" +
              num_token(mean) + "_s" + num_token(stdDev);
    }
};

using Param = WithParams<ResizeMirrorNormalizeParams>;
class ResizeMirrorNormalizeTest : public SkipListTest<Param> {};

TEST_P(ResizeMirrorNormalizeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ResizeMirrorNormalizeParams op = GetParam().op;
    const unsigned channels = channels_of(cfg.color);

    const HostTensor decoded = DecodeFixture(cfg);

    std::vector<float> mean(channels, op.mean);
    std::vector<float> stdDev(channels, op.stdDev);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalResizeMirrorNormalize(ctx, input, op.destW, op.destH, mean, stdDev,
                                   /*is_output=*/true, ROCAL_SCALING_MODE_STRETCH, /*max_size=*/{},
                                   /*resize_shorter=*/0, /*resize_longer=*/0,
                                   ROCAL_LINEAR_INTERPOLATION, /*mirror=*/nullptr, ROCAL_NONE,
                                   ROCAL_UINT8);
    });

    PinnedArray meanStorage(decoded.n * channels * sizeof(float));
    PinnedArray stdDevStorage(decoded.n * channels * sizeof(float));
    PinnedArray mirrorStorage(decoded.n * sizeof(Rpp32u));
    auto* meanArr = reinterpret_cast<float*>(meanStorage.data());
    auto* stdDevArr = reinterpret_cast<float*>(stdDevStorage.data());
    auto* mirror = reinterpret_cast<Rpp32u*>(mirrorStorage.data());
    for (unsigned i = 0; i < decoded.n * channels; ++i) {
        meanArr[i] = mean[i % channels];
        stdDevArr[i] = stdDev[i % channels];
    }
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
            return rppt_resize_mirror_normalize(srcPtr, srcDesc, dstPtr, dstDesc, imgSizes,
                                                BILINEAR, meanArr, stdDevArr, mirror, roi, roiType,
                                                h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, ResizeMirrorNormalizeTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<ResizeMirrorNormalizeParams>{{72, 96, 128.f, 1.2f}, {24, 18, 0.f, 1.f}})),
    op_config_name<ResizeMirrorNormalizeParams>);

}  // namespace
