/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 6 (port_remaining_op_switch_cases), 3 of 5 functions under unit_tests.cpp's case 106 --
// see tensor_min_test.cpp's header comment for the shared context. Oracle is rppt_tensor_mean.
// Output dtype is float (Rpp32f) on both sides for a U8 source -- confirmed from
// rppt_tensor_statistical_operations.cpp's tensor_mean_u8_f32_host dispatch, matching
// unit_tests.cpp's own ROCAL_FP32 request exactly (unlike TensorSum -- see tensor_sum_test.cpp).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

class TensorMeanTest : public SkipListTest<TestConfig> {};

TEST_P(TensorMeanTest, Correctness) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);
    const unsigned components = decoded.c == 1 ? 1u : 4u;
    const unsigned outLen = decoded.n * components;

    const ReductionTensor<float> actual =
        RunReductionOp<float>(cfg, [&](RocalContext ctx, RocalTensor input) {
            rocalTensorMean(ctx, input, /*is_output=*/true, ROCAL_NONE, ROCAL_FP32);
        });
    ASSERT_EQ(actual.data.size(), outLen);

    const std::vector<float> expected = CallRppReduction<float>(
        cfg, decoded, outLen,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RppPtr_t dstPtr, RpptROIPtr roi,
            RppBackend backend) {
            return rppt_tensor_mean(srcPtr, srcDesc, dstPtr, outLen, roi, XYWH, h.handle(),
                                    backend);
        });

    EXPECT_SCALAR_NEAR(actual.data.data(), expected.data(), outLen, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Statistical, TensorMeanTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
