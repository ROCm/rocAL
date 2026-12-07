/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 5 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 87
// ("Running rocalGaussianNoiseFixed", legacy mean=0.0, stddev=0.2, seed=1255459).
//
// conditional_execution: node_gaussian_noise.cpp only threads this through to the kernel when
// vx_rpp's version is >= 3.3.1 (an extra per-sample Rpp32s array rppt_gaussian_noise doesn't
// even have in the version actually installed here -- confirmed from its own signature, 7
// params, no conditional array). At this installed version the node falls back to its
// pre-3.3.1 call, which matches rppt_gaussian_noise's real signature (mean, stdDev, seed)
// exactly -- so this oracle needs no conditional-execution parameter at all, and
// rocalGaussianNoiseFixed's own default (1, "always execute") is passed through to the real
// pipeline for parity even though it is unused dead code at this RPP version.
//
// seed: forwarded as a single Rpp32u scalar straight to rppt_gaussian_noise, same convention as
// SnPNoiseFixed/ShotNoiseFixed in this wave.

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

constexpr float kMean = 0.0f, kStdDev = 0.2f;
constexpr unsigned kSeed = 1255459;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class GaussianNoiseFixedTest : public SkipListTest<Param> {};

TEST_P(GaussianNoiseFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalGaussianNoiseFixed(ctx, input, /*is_output=*/true, kMean, kStdDev,
                                static_cast<int>(kSeed), /*conditional_execution=*/1);
    });

    PinnedArray meanStorage(decoded.n * sizeof(float));
    PinnedArray stdDevStorage(decoded.n * sizeof(float));
    auto* mean = reinterpret_cast<float*>(meanStorage.data());
    auto* stdDev = reinterpret_cast<float*>(stdDevStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        mean[i] = kMean;
        stdDev[i] = kStdDev;
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_gaussian_noise(srcPtr, srcDesc, dstPtr, dstDesc, mean, stdDev,
                                               kSeed, roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, GaussianNoiseFixedTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
