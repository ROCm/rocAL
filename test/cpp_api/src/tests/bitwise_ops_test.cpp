/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 3 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's cases 81/82/83
// ("Running rocalBitwiseOps AND/OR/XOR"). Known defect + fix (same as phase_test.cpp, plan's
// "Already-known defects to carry forward" section): the second input is built via
// rocalRotateFixed(angle=45, ...), which on the default BILINEAR interpolation hits RPP's own
// open RotateTest.Correctness/*_a45_BILINEAR defect. Applying the already-documented fix: use
// NEAREST_NEIGHBOR interpolation for the second input's rotate instead, on both the actual
// (rocAL graph) and oracle (CallRpp2) sides. Case 84 (NOT, single real input) is ported
// separately in bitwise_not_test.cpp since it does not need a second input at all.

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

constexpr float kSecondInputRotationDegrees = 45.0f;

enum class BitwiseOpKind { AND, OR, XOR };

struct BitwiseOpParams {
    BitwiseOpKind kind;
    std::string name() const {
        switch (kind) {
            case BitwiseOpKind::AND: return "and";
            case BitwiseOpKind::OR: return "or";
            case BitwiseOpKind::XOR: return "xor";
        }
        return "unknown";
    }
};

RocalBitwiseOp rocal_op_for(BitwiseOpKind kind) {
    switch (kind) {
        case BitwiseOpKind::AND: return ROCAL_BITWISE_AND;
        case BitwiseOpKind::OR: return ROCAL_BITWISE_OR;
        case BitwiseOpKind::XOR: return ROCAL_BITWISE_XOR;
    }
    return ROCAL_BITWISE_AND;
}

RppStatus call_rppt_bitwise(BitwiseOpKind kind, RppPtr_t src1Ptr, RppPtr_t src2Ptr,
                            RpptDescPtr srcDesc, RppPtr_t dstPtr, RpptDescPtr dstDesc,
                            RpptROIPtr roi, RpptRoiType roiType, rppHandle_t handle,
                            RppBackend backend) {
    switch (kind) {
        case BitwiseOpKind::AND:
            return rppt_bitwise_and(src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, roi, roiType,
                                    handle, backend);
        case BitwiseOpKind::OR:
            return rppt_bitwise_or(src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, roi, roiType,
                                   handle, backend);
        case BitwiseOpKind::XOR:
            return rppt_bitwise_xor(src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, roi, roiType,
                                    handle, backend);
    }
    return RPP_ERROR;
}

using Param = WithParams<BitwiseOpParams>;
class BitwiseOpsTest : public SkipListTest<Param> {};

TEST_P(BitwiseOpsTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;
    const BitwiseOpParams op = GetParam().op;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        RocalTensor input2 = rocalRotateFixed(ctx, input, kSecondInputRotationDegrees,
                                              /*is_output=*/false, /*dest_width=*/0,
                                              /*dest_height=*/0,
                                              ROCAL_NEAREST_NEIGHBOR_INTERPOLATION);
        rocalBitwiseOps(ctx, input, input2, /*is_output=*/true, rocal_op_for(op.kind), ROCAL_NONE,
                        ROCAL_UINT8);
    });

    PinnedArray angleStorage(decoded.n * sizeof(float));
    auto* angle = reinterpret_cast<float*>(angleStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) angle[i] = kSecondInputRotationDegrees;

    const std::vector<std::uint8_t> rotated =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_rotate(srcPtr, srcDesc, dstPtr, dstDesc, angle, NEAREST_NEIGHBOR,
                                       roi, roiType, h.handle(), backend);
                });
    const HostTensor rotatedTensor{decoded.n, decoded.h, decoded.w, decoded.c, rotated};

    const std::vector<std::uint8_t> expected = CallRpp2(
        cfg, decoded, rotatedTensor, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t src1Ptr, RppPtr_t src2Ptr,
            RpptDescPtr dstDesc, RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType,
            RppBackend backend) {
            return call_rppt_bitwise(op.kind, src1Ptr, src2Ptr, srcDesc, dstPtr, dstDesc, roi,
                                     roiType, h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(
    Image_Filter, BitwiseOpsTest,
    ::testing::ValuesIn(with_params(
        make_configs({Color::RGB, Color::Gray}),
        std::vector<BitwiseOpParams>{{BitwiseOpKind::AND}, {BitwiseOpKind::OR},
                                     {BitwiseOpKind::XOR}})),
    op_config_name<BitwiseOpParams>);

}  // namespace
