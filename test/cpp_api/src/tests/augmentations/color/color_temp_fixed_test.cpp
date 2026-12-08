/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #5 of 10: exercises the legacy `rgb==0` invalid-combo guard. Ports the
// intent of unit_tests.cpp's case 43 ("Running rocalColorTempFixed"), which that file's own
// guard (`test_case == 43 && rgb == 0` -> "Not a valid option! Exiting!") marks RGB-only. This
// test's grid is RGB-only for the same reason -- rppt_color_temperature's own white-balance math
// is undefined on a single luma channel, not merely untested.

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

struct ColorTempParams {
    int adjustment;
    std::string name() const { return "adj" + num_token(static_cast<float>(adjustment)); }
};

using Param = WithParams<ColorTempParams>;
class ColorTempFixedTest : public SkipListTest<Param> {};

TEST_P(ColorTempFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ColorTempParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalColorTempFixed(ctx, input, op.adjustment, /*is_output=*/true, ROCAL_NONE,
                            ROCAL_UINT8);
    });

    PinnedArray adjustmentStorage(decoded.n * sizeof(Rpp32s));
    auto* adjustment = reinterpret_cast<Rpp32s*>(adjustmentStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) adjustment[i] = op.adjustment;

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_color_temperature(srcPtr, srcDesc, dstPtr, dstDesc, adjustment,
                                                  roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, ColorTempFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB}),
                                    std::vector<ColorTempParams>{{40}, {-40}, {0}})),
    op_config_name<ColorTempParams>);

}  // namespace
