/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #4 of 10: affine-matrix marshalling. Ports the intent of unit_tests.cpp's
// case 37 ("Running rocalWarpAffineFixed").
//
// rocalWarpAffineFixed takes the 6 affine coefficients as individual scalars
// (x0, x1, y0, y1, o0, o1); rppt_warp_affine takes one Rpp32f[6] per image. The per-image array
// order below ([x0, y0, x1, y1, o0, o1] -- NOT the [x0, x1, y0, y1, o0, o1] a naive reading of the
// parameter list would suggest) is confirmed against rocAL's own source
// (node_warp_affine.cpp's WarpAffineNode::init / update_affine_array, which builds its RPP affine
// array as `_affine[i*6+0]=x0, +1=y0, +2=x1, +3=y1, +4=o0, +5=o1`), not guessed.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <array>
#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

// [x0, x1, y0, y1, o0, o1], matching rocalWarpAffineFixed's own parameter order.
struct WarpAffineParams {
    float x0, x1, y0, y1, o0, o1;
    std::string label;
    std::string name() const { return label; }
};

using Param = WithParams<WarpAffineParams>;
class WarpAffineFixedTest : public SkipListTest<Param> {};

TEST_P(WarpAffineFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const WarpAffineParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalWarpAffineFixed(ctx, input, op.x0, op.x1, op.y0, op.y1, op.o0, op.o1,
                             /*is_output=*/true, cfg.size.h, cfg.size.w,
                             ROCAL_LINEAR_INTERPOLATION, ROCAL_NONE, ROCAL_UINT8);
    });

    // affineTensor layout: size batchSize * 6, [x0, y0, x1, y1, o0, o1] per image (see the file
    // comment above for where this order comes from).
    PinnedArray affineStorage(decoded.n * 6 * sizeof(float));
    auto* affine = reinterpret_cast<float*>(affineStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        float* a = affine + i * 6;
        a[0] = op.x0;
        a[1] = op.y0;
        a[2] = op.x1;
        a[3] = op.y1;
        a[4] = op.o0;
        a[5] = op.o1;
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, cfg.size.h, cfg.size.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_warp_affine(srcPtr, srcDesc, dstPtr, dstDesc, affine, BILINEAR,
                                            roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Geometric, WarpAffineFixedTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<WarpAffineParams>{
            {1.f, 0.f, 0.f, 1.f, 0.f, 0.f, "identity"},
            {1.f, 0.f, 0.f, 1.f, 5.f, 3.f, "shift"},
        })),
    op_config_name<WarpAffineParams>);

}  // namespace
