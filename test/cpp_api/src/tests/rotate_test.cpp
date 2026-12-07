/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 0 (random_ops_option_a plan): the pilot for Option A -- independently replicating
// rocAL's own seeded parameter draw inside this test, rather than reading the drawn value back
// out of rocAL's internals (Option B, rejected; see TESTING.md). This is the op used to
// empirically confirm seeded_random.hpp's kSkipDraws, so it is deliberately the simplest case:
// RotateNode (rocAL/include/augmentations/geometry_augmentations/node_rotate.h) declares exactly
// one ParameterVX<float> member:
//
//   RotateNode::RotateNode(...) : Node(inputs, outputs), _angle(ROTATE_ANGLE_RANGE[0],
//   ROTATE_ANGLE_RANGE[1]) {}
//   constexpr static float ROTATE_ANGLE_RANGE[2] = {0, 180};
//
// so this test's pipeline (reader -> decode -> rocalRotate(angle=NULL)) consumes exactly one
// ParameterFactory sub-seed -- index 0, since this slice's reader/decoder never touch
// ParameterFactory themselves (confirmed: only node_fused_jpeg_crop*.cpp does, among all
// loaders/readers, and this slice's add_reader() uses a plain FileSourceReader + TJDecoder, not
// the fused-crop path). Unlike rotate_fixed_test.cpp (which supplies an explicit angle, so RPP's
// math is all that's under test), this test calls plain rocalRotate with angle=NULL, so rocAL's
// own random-draw-and-marshal code path (ParameterVX::create_array/update_array, the per-sample
// renew_array() loop) is what's actually exercised -- see seeded_random.hpp's file comment for
// why this is a materially different code path from the Fixed siblings, not a redundant retest.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/seeded_random.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

// Copied from node_rotate.h's private ROTATE_ANGLE_RANGE -- that header is rocAL-internal, not
// part of the installed public API this test links against, so the two constants are duplicated
// here with this citation rather than #included.
constexpr float kAngleRangeStart = 0.f, kAngleRangeEnd = 180.f;

class RotateTest : public SkipListTest<TestConfig> {};

TEST_P(RotateTest, MatchesSeededDraw) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);

    // Real side: angle=NULL, so RotateNode draws its own angle array internally -- the actual
    // code path under test (see file comment above).
    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalRotate(ctx, input, /*is_output=*/true, /*angle=*/nullptr, cfg.size.w, cfg.size.h,
                   ROCAL_LINEAR_INTERPOLATION, ROCAL_NONE, ROCAL_UINT8);
    });

    // Oracle side: independently replicate the exact draw RotateNode's _angle member just made,
    // per sample, then feed it straight into rppt_rotate -- same call rotate_fixed_test.cpp
    // makes, just with a computed-not-literal angle array.
    SeededDrawSequence seq(kSeed);
    const std::vector<float> angles =
        ReplicateUniformDrawArray<float>(kAngleRangeStart, kAngleRangeEnd, seq.next(), decoded.n);

    PinnedArray angleStorage(decoded.n * sizeof(float));
    auto* angle = reinterpret_cast<float*>(angleStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) angle[i] = angles[i];

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, cfg.size.h, cfg.size.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_rotate(srcPtr, srcDesc, dstPtr, dstDesc, angle, BILINEAR, roi,
                                       roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, RotateTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
