/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #6 of 10: exercises the legacy `gpu==1` invalid-combo guard. Ports the
// intent of unit_tests.cpp's case 94 ("Running rocalColorJitterFixed"), which that file's own
// guards mark both HOST-only (`test_case == 93 || test_case == 94) && gpu == 1` ->
// "Not a valid option! Exiting!") and RGB-only (the same test_case values also appear in the
// `rgb == 0` guard list). rocal_api_augmentation.h's own doc comment on rocalColorJitterFixed
// agrees: "Supported on the CPU backend only... On a GPU context this call fails". This grid is
// therefore the one exception to make_configs()'s usual backend x color product -- it is
// constructed by hand below as a single HOST/RGB point, rather than filtered after the fact, so
// a HIP case is never generated (not generated-then-skipped; see skip_list.hpp's note on why a
// defensive skip-list entry exists for this op anyway).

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

struct ColorJitterParams {
    float brightness, contrast, hue, saturation;
    std::string label;
    std::string name() const { return label; }
};

using Param = WithParams<ColorJitterParams>;
class ColorJitterFixedTest : public SkipListTest<Param> {};

TEST_P(ColorJitterFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ColorJitterParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorJitterFixed(ctx, input, op.brightness, op.contrast, op.hue, op.saturation,
                              /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray brightnessStorage(decoded.n * sizeof(float));
    PinnedArray contrastStorage(decoded.n * sizeof(float));
    PinnedArray hueStorage(decoded.n * sizeof(float));
    PinnedArray saturationStorage(decoded.n * sizeof(float));
    auto* brightness = reinterpret_cast<float*>(brightnessStorage.data());
    auto* contrast = reinterpret_cast<float*>(contrastStorage.data());
    auto* hue = reinterpret_cast<float*>(hueStorage.data());
    auto* saturation = reinterpret_cast<float*>(saturationStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        brightness[i] = op.brightness;
        contrast[i] = op.contrast;
        hue[i] = op.hue;
        saturation[i] = op.saturation;
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_color_jitter(srcPtr, srcDesc, dstPtr, dstDesc, brightness, contrast, hue,
                                     saturation, roi, roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, ColorJitterFixedTest,
    ::testing::ValuesIn(with_params(
        std::vector<TestConfig>{TestConfig{RPP_HOST_BACKEND, Color::RGB, kDefaultSize}},
        std::vector<ColorJitterParams>{
            {1.2f, 1.1f, 10.f, 1.1f, "b1p2_c1p1_h10_s1p1"},
            {1.f, 1.f, 0.f, 1.f, "identity"},
        })),
    op_config_name<ColorJitterParams>);

}  // namespace
