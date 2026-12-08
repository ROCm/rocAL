/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 102
// ("Running rocalPosterizeFixed", legacy value num_bits=3). Bit-level truncation, no float math,
// so kExact applies.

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

struct PosterizeParams {
    unsigned numBits;
    std::string name() const { return "bits" + std::to_string(numBits); }
};

using Param = WithParams<PosterizeParams>;
class PosterizeFixedTest : public SkipListTest<Param> {};

TEST_P(PosterizeFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const PosterizeParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalPosterizeFixed(ctx, input, op.numBits, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray bitsStorage(decoded.n * sizeof(Rpp8u));
    auto* bits = reinterpret_cast<Rpp8u*>(bitsStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) bits[i] = static_cast<Rpp8u>(op.numBits);

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_posterize(srcPtr, srcDesc, dstPtr, dstDesc, bits, roi, roiType,
                                          h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Effects, PosterizeFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<PosterizeParams>{{3u}, {1u}, {7u}})),
    op_config_name<PosterizeParams>);

}  // namespace
