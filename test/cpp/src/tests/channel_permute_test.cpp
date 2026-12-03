/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 1 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 97
// ("Running rocalChannelPermute", legacy permutation {2,1,0} i.e. RGB->BGR). RGB-only: case 97 is
// in unit_tests.cpp's own rgb==0 invalid-combination guard (lines 593-603), and rppt_channel_permute
// itself requires c=3 (its own doc comment). rppt_channel_permute takes no ROI (confirmed via
// rppt_tensor_data_exchange_operations.h) and expects permutationTensor sized 3*n (3 values per
// image, not one value per image). Pure index reorder, no float math, so kExact applies.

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

struct ChannelPermuteParams {
    unsigned p0, p1, p2;
    std::string name() const {
        return "p" + std::to_string(p0) + std::to_string(p1) + std::to_string(p2);
    }
};

using Param = WithParams<ChannelPermuteParams>;
class ChannelPermuteTest : public SkipListTest<Param> {};

TEST_P(ChannelPermuteTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const ChannelPermuteParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    std::vector<unsigned> permutation{op.p0, op.p1, op.p2};
    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        rocalChannelPermute(ctx, input, permutation, /*is_output=*/true, ROCAL_NONE, ROCAL_UINT8);
    });

    PinnedArray permStorage(decoded.n * 3 * sizeof(Rpp32u));
    auto* perm = reinterpret_cast<Rpp32u*>(permStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        perm[i * 3 + 0] = op.p0;
        perm[i * 3 + 1] = op.p1;
        perm[i * 3 + 2] = op.p2;
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr /*roi*/, RpptRoiType /*roiType*/, RppBackend backend) {
            return rppt_channel_permute(srcPtr, srcDesc, dstPtr, dstDesc, perm, h.handle(),
                                        backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(
    Image_DataExchange, ChannelPermuteTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB}),
        std::vector<ChannelPermuteParams>{{2, 1, 0}, {1, 2, 0}, {0, 1, 2}})),
    op_config_name<ChannelPermuteParams>);

}  // namespace
