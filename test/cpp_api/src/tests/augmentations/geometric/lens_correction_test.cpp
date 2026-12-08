/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 18
// ("Running rocalLensCorrection"), legacy sample intrinsics calibrated for 640x480 used as-is
// (unit_tests.cpp never rescales fx/cx/fy/cy to the actual decode size, so this port doesn't
// either, even though this harness's own fixture is much smaller at 48x36).
//
// camera_matrix/distortion_coeffs expansion: node_lens_correction.cpp's init() expands rocAL's
// small CameraMatrix{fx,cx,fy,cy}/DistortionCoeffs{k1,k2,p1,p2,k3} structs into RPP's canonical
// 9-float camera matrix [fx,0,cx, 0,fy,cy, 0,0,1] and 8-float distortion vector
// [k1,k2,p1,p2,k3,0,0,0] per sample -- ported here verbatim.
//
// rowRemapTable/colRemapTable (despite being doc-labeled `[in]` in rppt_lens_correction's
// header) are confirmed, via node_lens_correction.cpp's vxExtRppLensCorrection call (which
// passes no remap-table arguments at all -- rocAL never populates them) and via RPP's own test
// (utilities/test/src/tests/image/geometric/lens_correction_test.cpp: "Scratch only; the op
// writes the map into them"), to be purely internal scratch buffers the op computes and writes
// into from camera_matrix+distortion itself, not genuinely caller-supplied data -- zero-
// initialized here and otherwise unused by this test. tableDescPtr describes those two scratch
// buffers: F32, single-channel, dense NHWC, same N/H/W as the image (RPP's own test builds this
// manually; RpptDesc's existing dense NHWC constructor at c=1 produces byte-identical strides,
// so it is reused here instead).
//
// rppt_lens_correction itself takes no interpolation parameter (confirmed from its own
// signature and from amd_rpp's LensCorrection.cpp kernel wrapper, which passes no such
// argument) -- the remap's interpolation is fixed internally, so there is nothing for this
// oracle call to choose.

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

// Legacy case 18's literal sample intrinsics (calibrated for 640x480, used as-is).
constexpr float kFx = 534.07088364f, kCx = 341.53407554f;
constexpr float kFy = 534.11914595f, kCy = 232.94565259f;
constexpr float kK1 = -0.29297164f, kK2 = 0.10770696f, kP1 = 0.00131038f, kP2 = -0.0000311f,
               kK3 = 0.0434798f;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class LensCorrectionTest : public SkipListTest<Param> {};

TEST_P(LensCorrectionTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        CameraMatrix cam{kFx, kCx, kFy, kCy};
        DistortionCoeffs dist{kK1, kK2, kP1, kP2, kK3};
        std::vector<CameraMatrix> camVec{cam};
        std::vector<DistortionCoeffs> distVec{dist};
        rocalLensCorrection(ctx, input, camVec, distVec, /*is_output=*/true);
    });

    // Per-sample 9-float camera matrix / 8-float distortion vector (node_lens_correction.cpp's
    // own expansion, see file comment above).
    PinnedArray cameraStorage(decoded.n * 9 * sizeof(float));
    PinnedArray distStorage(decoded.n * 8 * sizeof(float));
    auto* camera = reinterpret_cast<float*>(cameraStorage.data());
    auto* distortion = reinterpret_cast<float*>(distStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        float* c = camera + i * 9;
        c[0] = kFx;
        c[1] = 0.f;
        c[2] = kCx;
        c[3] = 0.f;
        c[4] = kFy;
        c[5] = kCy;
        c[6] = 0.f;
        c[7] = 0.f;
        c[8] = 1.f;
        float* d = distortion + i * 8;
        d[0] = kK1;
        d[1] = kK2;
        d[2] = kP1;
        d[3] = kP2;
        d[4] = kK3;
        d[5] = 0.f;
        d[6] = 0.f;
        d[7] = 0.f;
    }

    // Scratch remap tables (F32, single-channel, dense NHWC) + their shared descriptor -- see
    // file comment above.
    RpptDesc tableDesc(decoded.n, 1, decoded.h, decoded.w, RpptDataType::F32, RpptLayout::NHWC);
    const std::size_t tblCount = std::size_t(decoded.n) * decoded.h * decoded.w;
    PinnedArray rowTableStorage(tblCount * sizeof(float));
    PinnedArray colTableStorage(tblCount * sizeof(float));
    std::memset(rowTableStorage.data(), 0, rowTableStorage.bytes());
    std::memset(colTableStorage.data(), 0, colTableStorage.bytes());
    auto* rowTable = reinterpret_cast<float*>(rowTableStorage.data());
    auto* colTable = reinterpret_cast<float*>(colTableStorage.data());

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
            return rppt_lens_correction(srcPtr, srcDesc, dstPtr, dstDesc, rowTable, colTable,
                                        &tableDesc, camera, distortion, roi, roiType, h.handle(),
                                        backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kRoundingTolerance);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, LensCorrectionTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
