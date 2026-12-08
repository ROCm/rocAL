/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 39
// ("Running rocalJitterFixed", legacy value kernel_size=3). rocalJitterFixed's `seed` parameter
// (default 0, matching the legacy call's own implicit default) is handed to rppt_jitter verbatim
// -- jitter is itself an RNG-driven per-pixel offset, so unlike most ops in this slice, exact
// reproducibility by the oracle depends on both sides using the identical seed, not merely on
// marshalling floats/ints through correctly.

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

struct JitterParams {
    int kernelSize;
    int seed;
    std::string name() const { return "k" + std::to_string(kernelSize) + "_s" + std::to_string(seed); }
};

using Param = WithParams<JitterParams>;
class JitterFixedTest : public SkipListTest<Param> {};

TEST_P(JitterFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const JitterParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalJitterFixed(ctx, input, op.kernelSize, /*is_output=*/true, op.seed, ROCAL_NONE,
                         ROCAL_UINT8);
    });

    PinnedArray kernelSizeStorage(decoded.n * sizeof(Rpp32u));
    auto* kernelSize = reinterpret_cast<Rpp32u*>(kernelSizeStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) kernelSize[i] = static_cast<Rpp32u>(op.kernelSize);

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_jitter(srcPtr, srcDesc, dstPtr, dstDesc, kernelSize,
                               static_cast<Rpp32u>(op.seed), roi, roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Effects, JitterFixedTest,
    ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                    std::vector<JitterParams>{{3, 0}, {5, 7}})),
    op_config_name<JitterParams>);

}  // namespace
