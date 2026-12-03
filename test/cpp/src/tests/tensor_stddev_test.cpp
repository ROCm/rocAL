/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 6 (port_remaining_op_switch_cases), 4 of 5 functions under unit_tests.cpp's case 106 --
// see tensor_min_test.cpp's header comment for the shared context. rocalTensorStdDev is the one
// function of the five that takes a second input (a precomputed mean tensor), mirroring
// unit_tests.cpp's own construction exactly: `rocalTensorStdDev(handle, input, tensor_mean,
// false, ...)` chains off the is_output=false `tensor_mean` built earlier in that same case.
// Oracle is rppt_tensor_stddev, whose own meanTensor parameter is computed here via a direct
// rppt_tensor_mean call first (into pinned memory, not the plain host vector
// CallRppReduction<float> otherwise returns -- its own doc calls for "pinned / HIP memory (for
// HIP backend) or HOST memory (for HOST backend)" for this one parameter, same convention as
// every other per-sample parameter tensor in this slice, unlike the dst arrays CallRppReduction
// itself allocates).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cstring>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

class TensorStdDevTest : public SkipListTest<TestConfig> {};

TEST_P(TensorStdDevTest, Correctness) {
    const TestConfig cfg = GetParam();

    const HostTensor decoded = DecodeFixture(cfg);
    const unsigned components = decoded.c == 1 ? 1u : 4u;
    const unsigned outLen = decoded.n * components;

    const ReductionTensor<float> actual =
        RunReductionOp<float>(cfg, [&](RocalContext ctx, RocalTensor input) {
            RocalTensor meanTensor =
                rocalTensorMean(ctx, input, /*is_output=*/false, ROCAL_NONE, ROCAL_FP32);
            rocalTensorStdDev(ctx, input, meanTensor, /*is_output=*/true, ROCAL_NONE, ROCAL_FP32);
        });
    ASSERT_EQ(actual.data.size(), outLen);

    const std::vector<float> oracleMean = CallRppReduction<float>(
        cfg, decoded, outLen,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RppPtr_t dstPtr, RpptROIPtr roi,
            RppBackend backend) {
            return rppt_tensor_mean(srcPtr, srcDesc, dstPtr, outLen, roi, XYWH, h.handle(),
                                    backend);
        });
    PinnedArray meanStorage(outLen * sizeof(float));
    std::memcpy(meanStorage.data(), oracleMean.data(), meanStorage.bytes());
    auto* meanPtr = reinterpret_cast<float*>(meanStorage.data());

    const std::vector<float> expected = CallRppReduction<float>(
        cfg, decoded, outLen,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RppPtr_t dstPtr, RpptROIPtr roi,
            RppBackend backend) {
            return rppt_tensor_stddev(srcPtr, srcDesc, dstPtr, outLen, meanPtr, roi, XYWH,
                                      h.handle(), backend);
        });

    EXPECT_SCALAR_NEAR(actual.data.data(), expected.data(), outLen, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Statistical, TensorStdDevTest,
                         ::testing::ValuesIn(make_configs({Color::RGB, Color::Gray})),
                         config_param_name);

}  // namespace
