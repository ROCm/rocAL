/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 6 (port_remaining_op_switch_cases), 1 of 5 functions under unit_tests.cpp's case 106
// ("Running tensor reduction augmentations"). Unlike every other op in this slice,
// unit_tests.cpp's own case 106 calls rocalTensorMin with is_output=false -- its actual pipeline
// output is a separate, unrelated rocalCopy(input) -- so this result was never fetched or
// compared by the legacy harness at all (TESTING.md's "always auto-passed" note applies even
// more literally here: nothing downstream of this op was ever even read back). This test sets
// is_output=true instead, so the reduction result itself is actually exercised for the first
// time, against rppt_tensor_min as the oracle.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cstdint>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

class TensorMinTest : public SkipListTest<TestConfig> {};

TEST_P(TensorMinTest, Correctness) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);
    const unsigned components = decoded.c == 1 ? 1u : 4u;
    const unsigned outLen = decoded.n * components;

    const ReductionTensor<std::uint8_t> actual =
        RunReductionOp<std::uint8_t>(cfg, [&](RocalContext ctx, RocalTensor input) {
            rocalTensorMin(ctx, input, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
        });
    ASSERT_EQ(actual.data.size(), outLen);

    const std::vector<std::uint8_t> expected =
        CallRppReduction<std::uint8_t>(cfg, decoded, outLen,
                                        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr,
                                            RppPtr_t dstPtr, RpptROIPtr roi, RppBackend backend) {
                                            return rppt_tensor_min(srcPtr, srcDesc, dstPtr, outLen,
                                                                   roi, XYWH, h.handle(), backend);
                                        });

    EXPECT_SCALAR_NEAR(actual.data.data(), expected.data(), outLen, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Statistical, TensorMinTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
