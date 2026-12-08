/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 76
// ("Running rocalThreshold", legacy min={30,...}/max={100,...} per-channel, replicated across
// the batch). node_threshold.cpp's fill_vector_with_threshold_values() replicates a
// per-channel vector across every sample unchanged (no fraction/anchor-style conversion), so the
// oracle's per-sample min/max arrays are simply op.min/op.max repeated per image.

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

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class ThresholdTest : public SkipListTest<Param> {};

TEST_P(ThresholdTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);
    const unsigned channels = decoded.c;

    // Matches unit_tests.cpp case 76's rgb/gray split exactly.
    std::vector<float> minVal, maxVal;
    if (channels == 3) {
        minVal = {30.0f, 30.0f, 30.0f};
        maxVal = {100.0f, 100.0f, 100.0f};
    } else {
        minVal = {30.0f};
        maxVal = {100.0f};
    }

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalThreshold(ctx, input, minVal, maxVal, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray minStorage(static_cast<std::size_t>(decoded.n) * channels * sizeof(float));
    PinnedArray maxStorage(static_cast<std::size_t>(decoded.n) * channels * sizeof(float));
    auto* minArr = reinterpret_cast<float*>(minStorage.data());
    auto* maxArr = reinterpret_cast<float*>(maxStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        for (unsigned c = 0; c < channels; ++c) {
            minArr[i * channels + c] = minVal[c];
            maxArr[i * channels + c] = maxVal[c];
        }
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_threshold(srcPtr, srcDesc, dstPtr, dstDesc, minArr, maxArr, roi,
                                          roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Filter, ThresholdTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
