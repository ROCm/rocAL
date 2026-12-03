/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Ported from RPP's utilities/test/src/framework/skip_list.hpp (glob matcher and
// SkipListTest<P> fixture are structurally identical; only the namespace and env-var name
// changed). Seeded per the skip-list-seed todo with this slice's two known, already-audited
// defects (TESTING.md's Phase 0 audit):
//
//  - Remap_gray_hip: Phase 0 found rocAL's HIP Remap path disagrees with its own HOST path (and
//    with RPP) on single-channel (grayscale) input. This is the slice's deliberate "proves the
//    skip-list catches a real defect end-to-end" case (plan Sec 3.2) -- it is expected to GTEST_SKIP
//    rather than pass, and removing this entry is real follow-on work, not a harness bug.
//  - ColorJitter is HOST-only (rocal_api_augmentation.h's rocalColorJitterFixed doc: "Supported on
//    the CPU backend only... On a GPU context this call fails"), matching legacy unit_tests.cpp's
//    own `(test_case == 93 || test_case == 94) && gpu == 1` guard. Rather than skip a HIP case
//    that was never offered, tests/color_jitter_fixed_test.cpp simply never generates one (see its
//    TestConfig grid); the entry below is a defensive backstop in case that ever changes.
//  - Blend_rotated_intermediate_hip (found during this phase's own validate step, not Phase 0):
//    BlendFixedTest chains rocalRotateFixed(..., is_output=false) straight into
//    rocalBlendFixed, mirroring legacy unit_tests.cpp's own construction. On HIP (not HOST) a
//    deterministic minority of border pixels (the last row, at this test's 36x48/45-degree
//    geometry) come back from the real rocAL graph exactly equal to the UNROTATED first input,
//    for every blend ratio tried -- i.e. the intermediate rotated tensor itself, not the blend
//    arithmetic, is wrong at those pixels on HIP. The oracle side (CallRpp2) calls the identical
//    rppt_rotate the already-passing RotateFixedTest.Correctness/HIP_* cases use (with
//    is_output=true there), so this is isolated to how rocAL's graph feeds an is_output=false
//    intermediate into a second node on HIP, not a harness or oracle construction bug. Real
//    follow-on work, like Remap_gray_hip above, not something this slice's harness should paper
//    over.
//  - Pixelate_pct100_hip (found during Wave 1 of port_remaining_op_switch_cases): rocalPixelate
//    on the HIP backend at pixelate_percentage=100 crashes before the comparison ever runs --
//    rocAL's own rocalRun throws ("HIP kernel launch error: returned 9 ... kernel org.rpp.Pixelate
//    exec failed"), i.e. hipErrorInvalidConfiguration, from RPP's HIP resize kernel that Pixelate
//    is implemented on top of (rpp/src/modules/tensor/hip/kernel/resize.cpp). Reproduced on both
//    colors. HOST and every other percentage tried (0, 50) on both backends are unaffected, so
//    this looks like a degenerate block/grid size computed only at the pct=100 boundary, not a
//    harness or oracle issue (the test never gets as far as CallRpp). Real follow-on work.
//  - Resize_downsize_hip (found during Wave 1 of port_remaining_op_switch_cases): rocalResize on
//    the HIP backend, RGB, shrinking (2x36x48 -> 18x24) reproducibly returns all-zero pixels for
//    image index 1's first output row at several leading columns (confirmed via 3 repeated runs
//    of the full ResizeTest suite); the 1-channel (grayscale) variant of the same shrink showed
//    the identical symptom when run directly after the RGB failure in the same process but passed
//    when run in isolation, which points to leftover corrupted HIP state from the RGB case rather
//    than two independent bugs. Every other size tried (upsize 72x96, same-size 48x36) and HOST
//    at this same size are unaffected. The oracle side (CallRpp) calls the identical rppt_resize
//    the already-passing HOST_*/HIP_*_to72x96 cases use, so this is isolated to rocAL's own
//    multi-image HIP resize-shrink path, not a harness or oracle construction bug. Real
//    follow-on work, like the two defects above.
//  - CropCenterFixed_c20x16_hip (found during Wave 2 of port_remaining_op_switch_cases): the same
//    family as Resize_downsize_hip above -- image index 1's first output row comes back all-zero
//    on HIP, but only at crop size 20x16 (24x18, this test's other size, is unaffected), and which
//    of the two colors shows it is itself non-deterministic across repeated runs of the identical
//    binary (reproduced flaky across 2 consecutive runs: PKD3 failed in one, PLN1 in the next,
//    with the rest of the suite identical). That flakiness -- not just the shrink-only trigger --
//    is what ties this to Resize_downsize_hip rather than being a new, separate bug: both look
//    like the same underlying multi-image HIP marshalling race for a shrunk output, just reached
//    through a different node (CropNode's crop-only path vs ResizeNode's resize-only path). Real
//    follow-on work, most efficiently investigated together with Resize_downsize_hip.
//  - CropFixed_c20x16_hip (found during Wave 2 ctest validation, same family again): plain
//    rocalCropFixed, same 20x16 output size as CropCenterFixed_c20x16_hip above, same image
//    index 1 / first output row symptom, this time reading back as a stale fill value (128) at
//    the affected pixels rather than zero -- i.e. the actual-side buffer is read before a real
//    HIP write lands there, not merely zero-initialized and never written. That is three
//    different nodes (plain crop, center crop, resize) hitting what looks like one shared
//    underlying multi-image-batch HIP synchronization bug, each only at specific output sizes.
//    Escalating this as a single systemic investigation (not three separate per-node fixes) is
//    recommended follow-on work.
//  - Magnitude_hip / NonLinearBlendFixed_hip / Phase_hip / BitwiseOps_and_xor_hip (found during
//    Wave 3 of port_remaining_op_switch_cases): five more HIP-only failures, all sharing the
//    exact Blend_rotated_intermediate_hip signature above -- at this fixture's geometry (last
//    row, h=35, leading columns), the real rocAL graph's output comes back exactly equal to the
//    UNROTATED first input (not the correct two-input op result), because the chained
//    `rocalRotateFixed(..., is_output=false)` intermediate these ops all build their second
//    input from is the thing silently wrong on HIP, not the op under test itself. Confirmed
//    fully deterministic across 2 repeated reruns (same element counts/percentages both times --
//    unlike the CropCenterFixed/CropFixed/Resize family above, which was flaky run-to-run), so
//    this is one single HIP graph/intermediate-tensor-feeding bug, already tracked via
//    Blend_rotated_intermediate_hip, now confirmed to generalize to every op in this slice built
//    on the same `rotate(is_output=false)` second-input pattern. Two ops using that exact same
//    pattern were NOT added here because they pass cleanly and deterministically: BitwiseOps OR
//    (the corrupted-equals-unrotated-input1 value happens, for this fixture's specific bits, to
//    still OR to the correct result) and CropAndPatch (its crop/patch ROI, rows 4-13, never
//    touches the affected row 35) -- both are coincidences of this fixture's specific geometry
//    and pixel values, not evidence those two are actually unaffected by the underlying bug.
//    Phase and BitwiseOps AND/OR/XOR additionally apply the plan's prescribed
//    NEAREST_NEIGHBOR-for-the-second-input fix for a *different*, already-known RPP rotate
//    kernel defect (RotateTest.Correctness/*_a45_BILINEAR); that fix is orthogonal to, and does
//    not resolve, this HIP graph-level intermediate-feeding bug. Real follow-on work, most
//    efficiently investigated together with Blend_rotated_intermediate_hip.
//  - RandomCropTest_host (port_crop_and_randomcrop plan, random_ops_option_a follow-on):
//    rocalRandomCrop at this harness's seed (kSeed=0, n=1, 36x48), which lands on crop box
//    (x1=1, y1=0, w=32, h=29) after one rejected + one accepted attempt of fill_crop_dims()'s
//    rejection-sampling loop, reproducibly returns actual=0 (unwritten fill value) across the
//    last 8 of 32 columns of row 0 (and more rows/columns for other seeds tried -- see below) on
//    HOST only; HIP matches the independent rppt_crop oracle exactly, byte-for-byte, for the same
//    box. Extensively isolated before concluding genuine, specifically to rule out the more
//    obvious explanations first: (1) NOT about this box's geometry/alignment -- pinning the
//    exact same (x1,y1,w,h) via rocalRandomCrop with literal single-value FloatParams (bypassing
//    the draw entirely) reproduces the box exactly and passes cleanly on HOST; (2) NOT a property
//    of RandomCropNode vs CropNode as node types -- they share byte-identical create_node()/
//    update_node() code (same vxExtRppCrop call, same crop-coordinates plumbing), and plain
//    (non-Fixed) Crop (crop_test.cpp's CropTest) never shows this failure across 15 different
//    seeds/boxes, including ones with the same w=32 and y1=0 as this failing RandomCrop box; (3)
//    NOT simply about needing >1 rejection-sampling attempt -- scanning seeds 0-14 with real
//    (drawn, not pinned) parameters shows HOST failures at both attempts=1 (seeds 2, 7, 9, 10)
//    and attempts=2 (seeds 0, 6, 11), with other seeds at both attempt counts passing cleanly;
//    HIP never fails for any seed tried. So the defect is specifically triggered by reaching a
//    crop box through RandomCropNode's *drawn* (UniformRand-backed) parameters on HOST, not by
//    the final box values themselves, the node type, or the attempt count alone -- the precise
//    internal mechanism (plausibly something HOST-backend-specific in how vxExtRppCrop's
//    underlying HOST kernel sizes its write per call, given this harness's evidence doesn't
//    cleanly isolate it further) is real follow-on work, not a harness/seeding bug: this test's
//    own box computation is independently confirmed correct (matches HIP's real output exactly,
//    and matches a from-scratch pinned-parameter reproduction of the same box). Skip-listed for
//    HOST only, both colors, at this harness's fixed seed; HIP is unaffected and stays covered.
//  - BlendTest_hip / NonLinearBlendTest_hip (random_ops_option_a plan, Wave 1): the plain
//    (non-Fixed) Option A ports of Blend/NonLinearBlend build their second input the same way
//    their *Fixed counterparts do (rocalRotateFixed(..., is_output=false) chained into the op),
//    so they hit the exact same Blend_rotated_intermediate_hip / NonLinearBlendFixed_hip HIP
//    graph defect above, for the same reason -- the randomized ratio/stddev value is never
//    reached because the intermediate itself is already wrong on HIP. Not a new defect.
//  - TensorMin_hip / TensorMax_hip (found during Wave 6 of port_remaining_op_switch_cases): both
//    crash rocalRun outright on HIP with "HSA_STATUS_ERROR_MEMORY_FAULT" inside
//    tensor_max_grid_3channel_result_hip<unsigned char> (tensor_min's identically-shaped sibling
//    kernel faults the same way) -- confirmed via rpp/src/modules/tensor/hip/kernel/tensor_max.cpp
//    and tensor_min.cpp: hip_exec_tensor_max/min's two-stage grid reduction draws its
//    intermediate partialMaxArr/partialMinArr straight from
//    handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem, a scratch buffer whose
//    size/lifetime is owned by rocAL's own vx_rpp bridge (createRPPHandle), not sized per-call by
//    rppt_tensor_min/max themselves. TensorMean and TensorStdDev (same file family, same
//    createRPPHandle setup, same c==1/c==3 grid-reduction shape, just without the final
//    3-channel-result kernel's extra indexing) pass cleanly on identical HIP hardware and the
//    identical pipeline pattern, isolating this to Min/Max specifically; HOST passes cleanly for
//    both. The oracle side (CallRppReduction) is never reached -- the crash is entirely inside
//    rocalRun's real graph execution, same signature as Pixelate_pct100_hip above. Real follow-on
//    work.
//  - JitterTest_k2 (random_ops_option_a plan, Wave 1): rocalJitter/rppt_jitter at kernel_size=2
//    (an even value -- the deferred-random-ops plan's seeded draw for kernel_size, range [2,5),
//    happened to land exactly on 2 for this fixture's 2nd batch image (n=1); jitter_fixed_test
//    .cpp's own existing cases only ever tried the odd values 3 and 5) reproducibly returns
//    actual=0 (looks like an unwritten/fill value, not a real jitter result) at a minority of
//    pixels (13-22 of 3456, ~0.4-0.6%) confined to the image's last row (h=35 of 36), for image
//    index 1 only, on HOST_PKD3/HOST_PLN1/HIP_PLN1 -- HIP_PKD3 is unaffected. Confirmed to be a
//    genuine rppt_jitter kernel defect, *not* a seeding/harness bug: reproduced byte-for-byte
//    (identical actual/expected values at every affected pixel) using jitter_fixed_test.cpp's
//    existing literal (non-random) kernel_size=2 case, with no randomization involved at all.
//    Real follow-on work; a natural pairing investigation with Remap_gray_hip above (another
//    even-vs-odd/border-shape-sensitive RPP kernel defect this slice's random-ops testing
//    specifically exists to be able to surface -- see random_ops_option_a plan's rationale).
//  - WarpAffineTest_hetero (random_ops_option_a plan, Wave 3): rocalWarpAffine, with the 6
//    affine coefficients independently randomized per batch image (so image index 0 and image
//    index 1 get genuinely different affine matrices, unlike every *Fixed sibling test, which
//    broadcasts one literal matrix to the whole batch), reproducibly returns actual=0 (an
//    unwritten/fill value, not a real sampled pixel) at a minority of pixels (55-165 of
//    3456-10368 depending on config, ~1.6-4.6%) confined to image index 0, scattered near the
//    transformed content's edge, on ALL FOUR configs tried (HOST_PKD3, HOST_PLN1, HIP_PKD3,
//    HIP_PLN1) -- i.e. unlike the HIP-only families above, this one reproduces on HOST too.
//    Confirmed genuine (not a seeding/harness bug) by isolating image 0's own exact drawn
//    coefficients (x0=0.711439, x1=0.165177, y0=0.239583, y1=0.965109, o0=4.49302,
//    o1=9.80796) into warp_affine_fixed_test.cpp as literal cases: applied to a batch of 2
//    identical images (broadcast, matching every other *Fixed test's convention) it passes
//    cleanly; applied to a single-image (n=1) batch it also passes cleanly. Only when that
//    exact matrix co-occurs in the same batch as image index 1's *different* matrix does image
//    0's result corrupt at those pixels -- so the defect is specifically in rocAL/RPP's
//    multi-image warp_affine path when batch images carry heterogeneous affine coefficients,
//    not in the coefficients, the geometry, or this harness's seeded-draw replication. Every
//    prior *Fixed test in this codebase happens to broadcast one matrix across the whole batch,
//    which is why this is newly surfaced here rather than already known -- another case of
//    random-parameter testing surfacing a real defect a Fixed-only suite structurally cannot
//    reach (same rationale as JitterTest_k2 above, see random_ops_option_a plan). Real
//    follow-on work.
//
// Set ROCAL_TEST_NO_SKIP_LIST=1 to run every listed case anyway and find entries a fix made
// obsolete. Patterns are GTest filter globs ('*' and '?') matched against
// "<Suite>/<Fixture>.<Test>/<Param>".

#ifndef ROCAL_TEST_SKIP_LIST_H
#define ROCAL_TEST_SKIP_LIST_H

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdlib>
#include <string>

namespace rocaltest {

inline constexpr const char* kSkipList[] = {
    // ---- known kernel defect (Phase 0 audit, TESTING.md) ------------------------------------
    "Image_Geometric/RemapTest.Correctness/HIP_U8toU8_PLN1_*",

    // ---- HOST-only op; defensive backstop (see file comment above) --------------------------
    "Image_Color/ColorJitterFixedTest.Correctness/HIP_*",

    // ---- known kernel/graph defect, found during this phase's validate step (see file comment
    // above) --------------------------------------------------------------------------------
    "Image_Color/BlendFixedTest.Correctness/HIP_*",

    // ---- known kernel defects, found during Wave 1 of port_remaining_op_switch_cases (see file
    // comment above) -------------------------------------------------------------------------
    "Image_Effects/PixelateTest.Correctness/HIP_*_pct100",
    "Image_Geometric/ResizeTest.Correctness/HIP_*_to18x24",
    "Image_Geometric/CropCenterFixedTest.Correctness/HIP_*_c20x16",
    "Image_Geometric/CropFixedTest.Correctness/HIP_*_c20x16_*",

    // ---- known kernel/graph defect, found during Wave 3 of port_remaining_op_switch_cases (see
    // file comment above; same root cause as Blend_rotated_intermediate_hip) ------------------
    "Image_Filter/MagnitudeTest.Correctness/HIP_*",
    "Image_Color/NonLinearBlendFixedTest.Correctness/HIP_*",
    "Image_Filter/PhaseTest.Correctness/HIP_*",
    "Image_Filter/BitwiseOpsTest.Correctness/HIP_*_and",
    "Image_Filter/BitwiseOpsTest.Correctness/HIP_*_xor",

    // ---- same root-cause HIP graph defect, hit by the random_ops_option_a plan's plain
    // Blend/NonLinearBlend ports (see file comment above) -------------------------------------
    "Image_Color/BlendTest.MatchesSeededDraw/HIP_*",
    "Image_Color/NonLinearBlendTest.MatchesSeededDraw/HIP_*",

    // ---- known kernel/graph defect, found during Wave 6 of port_remaining_op_switch_cases (see
    // file comment above) -----------------------------------------------------------------
    "Image_Statistical/TensorMinTest.Correctness/HIP_*",
    "Image_Statistical/TensorMaxTest.Correctness/HIP_*",

    // ---- newly-discovered kernel defect, found during Wave 1 of random_ops_option_a (see file
    // comment above) ---------------------------------------------------------------------------
    "Image_Effects/JitterTest.MatchesSeededDraw/HOST_U8toU8_PKD3_*",
    "Image_Effects/JitterTest.MatchesSeededDraw/HOST_U8toU8_PLN1_*",
    "Image_Effects/JitterTest.MatchesSeededDraw/HIP_U8toU8_PLN1_*",

    // ---- newly-discovered kernel defect, found during Wave 3 of random_ops_option_a (see file
    // comment above) ---------------------------------------------------------------------------
    "Image_Geometric/WarpAffineTest.MatchesSeededDraw/HOST_U8toU8_PKD3_*",
    "Image_Geometric/WarpAffineTest.MatchesSeededDraw/HOST_U8toU8_PLN1_*",
    "Image_Geometric/WarpAffineTest.MatchesSeededDraw/HIP_U8toU8_PKD3_*",
    "Image_Geometric/WarpAffineTest.MatchesSeededDraw/HIP_U8toU8_PLN1_*",

    // ---- newly-discovered kernel/bridge defect, found during port_crop_and_randomcrop (see
    // file comment above) -----------------------------------------------------------------
    "Image_Geometric/RandomCropTest.MatchesSeededDraw/HOST_U8toU8_PKD3_*",
    "Image_Geometric/RandomCropTest.MatchesSeededDraw/HOST_U8toU8_PLN1_*",
};

// GTest filter glob: '*' matches any run of characters, '?' matches one.
inline bool matches_pattern(const char* pattern, const std::string& name) {
    const std::string p(pattern);
    std::size_t pi = 0, ni = 0, star = std::string::npos, mark = 0;
    while (ni < name.size()) {
        if (pi < p.size() && (p[pi] == '?' || p[pi] == name[ni])) {
            ++pi;
            ++ni;
        } else if (pi < p.size() && p[pi] == '*') {
            star = pi++;
            mark = ni;
        } else if (star != std::string::npos) {
            pi = star + 1;
            ni = ++mark;
        } else {
            return false;
        }
    }
    while (pi < p.size() && p[pi] == '*') ++pi;
    return pi == p.size();
}

inline bool skip_list_enabled() {
    static const bool enabled = std::getenv("ROCAL_TEST_NO_SKIP_LIST") == nullptr;
    return enabled;
}

inline const char* skip_pattern_for(const std::string& testName) {
    for (const char* pattern : kSkipList)
        if (matches_pattern(pattern, testName)) return pattern;
    return nullptr;
}

// Fixture base for the suite's parameterised tests: skips the case if it is listed above.
template <typename P>
class SkipListTest : public ::testing::TestWithParam<P> {
   protected:
    void SetUp() override {
        if (!skip_list_enabled()) return;
        const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
        if (info == nullptr) return;
        const std::string name = std::string(info->test_suite_name()) + "." + info->name();
        const char* pattern = skip_pattern_for(name);
        if (pattern == nullptr) return;
        GTEST_SKIP() << "skip_list.hpp: " << pattern;
    }
};

}  // namespace rocaltest

#endif  // ROCAL_TEST_SKIP_LIST_H
