/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 5 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 89
// ("Running rocalShotNoiseFixed", legacy noise_factor=80.0, seed=1255459). Seed forwarded
// straight through as a single Rpp32u scalar to rppt_shot_noise, same convention as
// SnPNoiseFixed/GaussianNoiseFixed in this wave.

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

constexpr float kNoiseFactor = 80.0f;
constexpr unsigned kSeed = 1255459;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class ShotNoiseFixedTest : public SkipListTest<Param> {};

TEST_P(ShotNoiseFixedTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalShotNoiseFixed(ctx, input, kNoiseFactor, /*is_output=*/true,
                            static_cast<int>(kSeed));
    });

    PinnedArray noiseFactorStorage(decoded.n * sizeof(float));
    auto* noiseFactor = reinterpret_cast<float*>(noiseFactorStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) noiseFactor[i] = kNoiseFactor;

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_shot_noise(srcPtr, srcDesc, dstPtr, dstDesc, noiseFactor, kSeed,
                                           roi, roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, ShotNoiseFixedTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
