/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 58
// ("Running Transpose"), swapping height and width. rocalTranspose takes `perm` in the
// PHYSICAL storage-axis order rocAL already uses (NHWC for RGB -> perm={1,0,2} swaps the
// physical H,W axes; NCHW for Gray -> perm={0,2,1} keeps physical axis0 (C) fixed and swaps
// physical axes 1,2 (H,W)) -- confirmed via node_transpose.cpp's update_node(), which special-
// cases exactly these two literal arrays when adjusting the output ROI for an NHWC/NCHW input.
// Both literals perform the SAME semantic operation (swap H and W, keep C), which is why
// unit_tests.cpp picks the array based on `rgb`.
//
// rppt_transpose's own permTensor (RPP's test suite confirms, see
// utilities/test/src/tests/misc/geometric/transpose_test.cpp's comment: "the batch axis is
// neither permuted nor part of perm") always addresses the per-sample axes in this harness's
// own CANONICAL (h, w, c) order (CallRppGeneric/make_generic_desc builds every descriptor with
// dims=[n,h,w,c] regardless of color), so the oracle's permTensor is always {1, 0, 2} (swap h
// and w) -- one literal for both colors, unlike rocalTranspose's own two.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cstring>
#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class TransposeTest : public SkipListTest<Param> {};

TEST_P(TransposeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    std::vector<unsigned> permLegacy =
        cfg.color == Color::RGB ? std::vector<unsigned>{1, 0, 2} : std::vector<unsigned>{0, 2, 1};
    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        std::vector<unsigned> perm = permLegacy;
        rocalTranspose(ctx, input, perm, /*is_output=*/true, ROCAL_NONE);
    });

    // Oracle's permTensor is always {1, 0, 2} in canonical (h, w, c) order (see file comment).
    PinnedArray permStorage(3 * sizeof(Rpp32u));
    auto* permOracle = reinterpret_cast<Rpp32u*>(permStorage.data());
    permOracle[0] = 1;
    permOracle[1] = 0;
    permOracle[2] = 2;

    const std::vector<std::uint8_t> expected =
        CallRppGeneric(cfg, decoded, /*dstH=*/decoded.w, /*dstW=*/decoded.h, /*dstC=*/decoded.c,
                       [&](RppHandle& h, RpptGenericDescPtr srcDesc, RppPtr_t srcPtr,
                           RpptGenericDescPtr dstDesc, RppPtr_t dstPtr, Rpp32u* roi,
                           RppBackend backend) {
                           return rppt_transpose(srcPtr, srcDesc, dstPtr, dstDesc, permOracle,
                                                 roi, h.handle(), backend);
                       });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, TransposeTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
