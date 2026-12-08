/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 19
// ("Running rocalPixelate"), run at rocalPixelate's own default pixelate_percentage=50.0 (legacy
// passed none explicitly either). rppt_pixelate additionally needs a float32 scratch buffer sized
// n * srcDesc->strides.nStride * sizeof(Rpp32f) (per its own doc comment), backend-resident the
// same way src/dst are -- allocated locally here (not via CallRpp, which has no op-specific
// scratch concept) using the same PinnedArray/DeviceTensor primitives CallRpp itself is built on.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

struct PixelateParams {
    float percentage;
    std::string name() const { return "pct" + num_token(percentage); }
};

using Param = WithParams<PixelateParams>;
class PixelateTest : public SkipListTest<Param> {};

TEST_P(PixelateTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const PixelateParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalPixelate(ctx, input, /*is_output=*/true, op.percentage, ROCAL_NONE, ROCAL_UINT8);
    });

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            const std::size_t scratchBytes =
                std::size_t(srcDesc->n) * srcDesc->strides.nStride * sizeof(Rpp32f);
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
            if (backend == RPP_HIP_BACKEND) {
                DeviceTensor scratch(scratchBytes);
                return rppt_pixelate(srcPtr, srcDesc, dstPtr, dstDesc, scratch.data(),
                                     op.percentage, roi, roiType, h.handle(), backend);
            }
#endif
            PinnedArray scratch(scratchBytes);
            return rppt_pixelate(srcPtr, srcDesc, dstPtr, dstDesc, scratch.data(), op.percentage,
                                 roi, roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Effects, PixelateTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<PixelateParams>{{50.f}, {0.f}, {100.f}})),
    op_config_name<PixelateParams>);

}  // namespace
