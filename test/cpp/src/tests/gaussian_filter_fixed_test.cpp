/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Representative op #8 of 10: kernel-size + border-type parameter marshalling. Ports the intent
// of unit_tests.cpp's case 71 ("Running rocalGaussianFilterFixed").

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

struct GaussianFilterParams {
    float stdDev;
    unsigned kernelSize;
    std::string name() const {
        return "k" + std::to_string(kernelSize) + "_sd" + num_token(stdDev);
    }
};

using Param = WithParams<GaussianFilterParams>;
class GaussianFilterFixedTest : public SkipListTest<Param> {};

TEST_P(GaussianFilterFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const GaussianFilterParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalGaussianFilterFixed(ctx, input, op.stdDev, op.kernelSize, ROCAL_REPLICATE,
                                 /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray stdDevStorage(decoded.n * sizeof(float));
    auto* stdDev = reinterpret_cast<float*>(stdDevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) stdDev[i] = op.stdDev;

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_gaussian_filter(srcPtr, srcDesc, dstPtr, dstDesc, stdDev, op.kernelSize,
                                        RpptImageBorderType::REPLICATE, roi, roiType, h.handle(),
                                        backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Filter, GaussianFilterFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<GaussianFilterParams>{{1.f, 3}, {2.f, 5}})),
    op_config_name<GaussianFilterParams>);

}  // namespace
