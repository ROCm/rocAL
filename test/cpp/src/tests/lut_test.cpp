/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 100
// ("Running rocalLUT"). rocalLUT's own declared signature (rocal_api_augmentation.h) takes no
// LUT table argument at all -- node_lut.cpp's LutNode::create_lut_tensor()/init_lut_buffer()
// always builds the SAME hardcoded 256-entry inverted table internally (`lut8u[i] = 255 - i`),
// ignoring any caller input. This resolves the deferred "256 vs 65536 doc ambiguity" concern
// from Waves 1/2: there is no way to pass a different-sized table through rocalLUT in the first
// place, so the oracle only needs to replicate this one fixed 256-entry table, matching
// rppt_lut's `lutPtr` pointer directly.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <array>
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

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class LutTest : public SkipListTest<Param> {};

TEST_P(LutTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalLUT(ctx, input, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    // Matches node_lut.cpp's init_lut_buffer() exactly: lut[i] = 255 - i, for i in [0, 256).
    std::array<std::uint8_t, 256> lutTable{};
    for (unsigned i = 0; i < 256; ++i) lutTable[i] = static_cast<std::uint8_t>(255 - i);
    PinnedArray lutStorage(lutTable.size());
    std::memcpy(lutStorage.data(), lutTable.data(), lutTable.size());

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_lut(srcPtr, srcDesc, dstPtr, dstDesc, lutStorage.data(), roi,
                                    roiType, h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Color, LutTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
