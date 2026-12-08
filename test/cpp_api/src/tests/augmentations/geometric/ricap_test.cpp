/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 80
// ("Running rocalRicap"), scaled to this slice's 48x36 decode size (legacy's own W/2,H/2
// quadrant math carries over unchanged -- it stays valid at any even size). Ricap only reads
// from the SAME tensor (permutation picks among batch indices, not a second real input), so this
// stays a single-source CallRpp, not CallRpp2.
//
// Known issue (plan's "Already-known defects to carry forward" section): "TESTING.md flags this
// as passing the *old* comparator only because the stored golden was generated from an
// already-buggy RPP build. The new live-oracle approach should correctly surface the real
// defect this time -- expect a new skip-list entry, not a bug in the harness."
//
// permutation/crop_rois convention check: node_ricap.cpp's create_tensor_with_replication
// copies both vectors straight through with no transform (replicating a single
// 4-/16-element pattern across the batch when given exactly one), matching rppt_ricap's own
// `permutationTensor` (Rpp32u, size batchSize*4) and `roiPtrInputCropRegion` (RpptROI, size
// batchSize*4 ROIs = batchSize*16 ints in XYWH) directly.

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
class RicapTest : public SkipListTest<Param> {};

TEST_P(RicapTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);

    // Matches unit_tests.cpp case 80's derivation exactly (width/height there is the decode
    // size, cfg.size.w/cfg.size.h here): 4 quadrants, each batch index's own permutation entry
    // picking which batch sample's pixels fill that quadrant.
    const int qw = std::max(1, static_cast<int>(cfg.size.w) / 2);
    const int qh = std::max(1, static_cast<int>(cfg.size.h) / 2);
    const std::vector<unsigned> permutationVec{0, 1, 1, 0, 1, 0, 0, 1};
    const std::vector<int> cropRoisVec{0, 0, qw, qh, qw, 0, qw, qh, 0, qh, qw, qh, qw, qh, qw, qh};

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        std::vector<unsigned> permutation = permutationVec;
        std::vector<int> cropRois = cropRoisVec;
        rocalRicap(ctx, input, /*is_output=*/true, permutation, cropRois, ROCAL_NONE,
                  ROCAL_UINT8);
    });

    // rppt_ricap's permutationTensor/roiPtrInputCropRegion are each batchSize*4-sized (4
    // quadrants per sample). node_ricap.cpp's create_tensor_with_replication() only replicates a
    // single 4-element pattern across the batch when the caller's vector is EXACTLY 4 elements
    // long; our permutationVec (matching unit_tests.cpp case 80's own 8-element literal) is
    // N*4 == 8 for this harness's batch size of 2, i.e. already one distinct 4-element segment
    // per sample, copied straight through with no replication. Index per-sample segments
    // directly rather than assuming replication.
    PinnedArray permStorage(decoded.n * 4 * sizeof(Rpp32u));
    auto* perm = reinterpret_cast<Rpp32u*>(permStorage.data());
    const bool replicatePerm = (permutationVec.size() == 4);
    for (unsigned i = 0; i < decoded.n; ++i)
        for (unsigned k = 0; k < 4; ++k)
            perm[i * 4 + k] = replicatePerm ? permutationVec[k] : permutationVec[i * 4 + k];

    PinnedArray roiStorage(decoded.n * 4 * sizeof(RpptROI));
    auto* roiQuadrants = reinterpret_cast<RpptROI*>(roiStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        for (unsigned q = 0; q < 4; ++q) {
            RpptROI& r = roiQuadrants[i * 4 + q];
            r.xywhROI.xy.x = cropRoisVec[q * 4 + 0];
            r.xywhROI.xy.y = cropRoisVec[q * 4 + 1];
            r.xywhROI.roiWidth = cropRoisVec[q * 4 + 2];
            r.xywhROI.roiHeight = cropRoisVec[q * 4 + 3];
        }
    }

    const std::vector<std::uint8_t> expected = CallRpp(
        cfg, decoded, decoded.h, decoded.w,
        [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
            RppPtr_t dstPtr, RpptROIPtr /*fullFrameRoi*/, RpptRoiType roiType,
            RppBackend backend) {
            return rppt_ricap(srcPtr, srcDesc, dstPtr, dstDesc, perm, roiQuadrants, roiType,
                              h.handle(), backend);
        });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Geometric, RicapTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
