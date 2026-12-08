/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 57
// ("Running Normalize", legacy axes={0,1}, mean={128,128,128}, std_dev={1.2,1.2,1.2},
// scale=1.0, shift=0.0, output dtype explicitly ROCAL_UINT8 -- rocalNormalize's OWN default is
// ROCAL_FP32, but this slice's harness is U8-only throughout, so the explicit override is load-
// bearing here, not a no-op).
//
// axisMask convention: node_normalize.cpp's NormalizeNode::init() ORs `1 << axes[d]` for each
// axis, giving axisMask=3 for axes={0,1} -- bits 0 and 1 set, bit 2 (channel) clear. Confirmed
// against RPP's own rppt_normalize/test suite convention: axisMask bit k reduces (collapses)
// per-sample axis k of the canonical (h, w, c) triple -- h=axis0, w=axis1, c=axis2 -- with no
// translation needed between rocAL's and RPP's bit conventions. axisMask=3 therefore reduces h
// and w, leaving one mean/stdDev value per channel (3 for RGB, 1 for Gray) -- matching
// unit_tests.cpp's own 3-element arrays for the RGB case exactly (adjusted to a 1-element array
// here for Gray, same reasoning CropMirrorNormalize/ColorCast already use elsewhere in this
// slice for the rgb/gray split).
//
// node_normalize.cpp replicates that one parameter block per sample unchanged (`mean_vec[i *
// mean_stddev_array_size + ...] = _mean[k]`), matching rppt_normalize's own per-sample
// meanTensor/stdDevTensor convention directly -- no further transform needed.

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

constexpr Rpp32u kAxisMask = 0x3;  // axes={0,1}: reduce h and w, keep per-channel c.
constexpr float kScale = 1.0f;
constexpr float kShift = 0.0f;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class NormalizeTest : public SkipListTest<Param> {};

TEST_P(NormalizeTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);
    const unsigned channels = decoded.c;

    std::vector<float> meanVec, stdDevVec;
    if (channels == 3) {
        meanVec = {128.0f, 128.0f, 128.0f};
        stdDevVec = {1.2f, 1.2f, 1.2f};
    } else {
        meanVec = {128.0f};
        stdDevVec = {1.2f};
    }

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        std::vector<unsigned> axes{0, 1};
        std::vector<float> mean = meanVec;
        std::vector<float> stdDev = stdDevVec;
        rocalNormalize(ctx, input, axes, mean, stdDev, /*is_output=*/true, kScale, kShift,
                       ROCAL_UINT8);
    });

    PinnedArray meanStorage(static_cast<std::size_t>(decoded.n) * channels * sizeof(float));
    PinnedArray stdDevStorage(static_cast<std::size_t>(decoded.n) * channels * sizeof(float));
    auto* meanArr = reinterpret_cast<float*>(meanStorage.data());
    auto* stdDevArr = reinterpret_cast<float*>(stdDevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        for (unsigned c = 0; c < channels; ++c) {
            meanArr[i * channels + c] = meanVec[c];
            stdDevArr[i * channels + c] = stdDevVec[c];
        }
    }

    const std::vector<std::uint8_t> expected = CallRppGeneric(
        cfg, decoded, decoded.h, decoded.w, decoded.c,
        [&](RppHandle& h, RpptGenericDescPtr srcDesc, RppPtr_t srcPtr, RpptGenericDescPtr dstDesc,
            RppPtr_t dstPtr, Rpp32u* roi, RppBackend backend) {
            return rppt_normalize(srcPtr, srcDesc, dstPtr, dstDesc, kAxisMask, meanArr, stdDevArr,
                                  /*computeMeanStddev=*/0, kScale, kShift, roi, h.handle(),
                                  backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Filter, NormalizeTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
