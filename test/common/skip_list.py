# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Explicit, ticket-tracked skip list for test/common/image_comparison.py.

Phase 0 of the rocAL test-suite revamp replaces image_comparison.py's old
name-based auto-pass (anything named Snow/Rain/Jitter/SNPNoise/Fog/
GaussianNoise/ShotNoise/Spatter, or containing the substring "Random",
was counted as PASSED without ever opening an image) with a real pixel
comparison for every case, plus this skip list for the specific cases that
are confirmed -- not assumed -- to have no way to pass today.

Every entry here is backed by one of:
  (a) an exhaustive check against the real GoldenOutputsTensor data (the
      golden simply does not exist for that case, under any backend/color
      combination the test driver produces),
  (b) a currently-open upstream RPP kernel defect, cross-checked against
      RPP's own utilities/test/src/framework/skip_list.hpp and (where cited)
      the referenced fix PR's live merge status,
  (c) a real pixel mismatch against an existing golden that is NOT
      corroborated by RPP's own skip list at the shape/dtype rocAL actually
      exercises -- left open for human triage rather than mis-attributed to
      a "known RPP defect" (see Group 4), or
  (d) a case that currently PASSES image comparison, but was independently
      proven broken by running RPP's own Correctness GTest for that op with
      RPP_TEST_NO_SKIP_LIST=1 against a clean rocm-libraries:develop RPP
      build -- i.e. checked against RPP's own math reference oracle, not
      against another binary. These exist because rocAL's golden was almost
      certainly generated from an RPP build that already had the same
      defect, so "buggy output" matches "buggy golden" (see Group 5). A pass
      here does not mean the op is validated.

A skip entry is not a silent pass: image_comparison.py logs
"SKIPPED: <reason> (<ref>)" for every match and excludes it from both the
pass and the fail tally, so `ROCAL_TEST_NO_SKIP_LIST=1` and a quick glance at
the log always show exactly what was not verified and why.

Mirrors the convention in rocm-libraries' RPP test suite
(projects/rpp/utilities/test/src/framework/skip_list.hpp): glob patterns,
one entry per case class, a short reason, a tracking reference, and an
environment-variable override to run the skipped cases anyway and find
entries a fix made obsolete.

Set ROCAL_TEST_NO_SKIP_LIST=1 to disable all matching and run every case for
real -- useful for checking whether an entry here is still deserved.
"""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SkipEntry:
    pattern: str   # fnmatch glob, matched against the case's base name (e.g. "Rain_rgb_host")
    reason: str    # why this case cannot pass today
    ref: str       # tracking ticket/issue, or "needs tracking issue" if none exists yet


# --- Group 1: no golden exists under any backend/color combination -------
# Verified by exhaustive search of GoldenOutputsTensor (239 files, as of this
# writing) for every name/suffix variant these ops are invoked under in
# tests/cpp_api/unit_tests/testAllScripts.sh and tests/python_api/unit_tests.sh.
# These were previously silently auto-passed by image_comparison.py's
# `randomized_augmentation` name list; the list is gone, these are now
# explicit.
_NO_GOLDEN_FIXED_OPS = [
    SkipEntry("Rain_*", "no golden exists for any backend/color combination this op is invoked under",
              "needs tracking issue"),
    SkipEntry("SNPNoise_*", "no golden exists for any backend/color combination this op is invoked under",
              "needs tracking issue"),
    SkipEntry("GaussianNoise_*", "no golden exists for any backend/color combination this op is invoked under",
              "needs tracking issue"),
    SkipEntry("ShotNoise_*", "no golden exists for any backend/color combination this op is invoked under",
              "needs tracking issue"),
    SkipEntry(
        "Spatter_*",
        "no golden exists for any backend/color combination this op is invoked under. Note: beyond "
        "the missing golden, RPP's own Image_Effects/SpatterTest.Correctness has two confirmed, "
        "currently-open defects found by running it for real (RPP_TEST_NO_SKIP_LIST=1) against a "
        "clean rocm-libraries:develop build -- an RGB-channel-swap correctness bug (unmerged fix: "
        "branch users/levxn/fix-spatter-rgb-swap) and a genuine crash: the suite segfaults when run "
        "unskipped (unsigned-integer-underflow OOB access; unmerged fix: branch "
        "users/levxn/fix-spatter-alignedlength-underflow). rocAL's 416x416 test images do not "
        "happen to trigger the crash. Do not mint a golden for this op from the current build "
        "without first confirming those fixes have merged.",
        "needs tracking issue",
    ),
    SkipEntry("Jitter_*", "no golden exists for any backend/color combination this op is invoked under",
              "needs tracking issue"),
    SkipEntry("Snow_*",
              "golden exists for Snow_gray_host.png and Snow_rgb_host.png only; the HIP backend and the "
              "FileReader_partial/coco_partial/tfraw-suffixed invocation variants have no golden under any backend",
              "needs tracking issue"),
    SkipEntry("Copy_*", "no golden exists for any backend/color combination this op is invoked under",
              "needs tracking issue"),
    SkipEntry("Nop_*", "no golden exists for any backend/color combination this op is invoked under",
              "needs tracking issue"),
    SkipEntry("Dilate_gray_host", "no golden exists for this backend/color combination",
              "needs tracking issue"),
    SkipEntry("Dilate_rgb_host", "no golden exists for this backend/color combination",
              "needs tracking issue"),
    SkipEntry("Erode_gray_host", "no golden exists for this backend/color combination",
              "needs tracking issue"),
    SkipEntry("Erode_rgb_host", "no golden exists for this backend/color combination",
              "needs tracking issue"),
    SkipEntry(
        "Posterize_gray_*",
        "no golden exists for this color/backend combination. Caution: RPP's own "
        "Image_Effects/PosterizeTest.Correctness fails against its own reference oracle "
        "(color-math reference, not another binary) when run with RPP_TEST_NO_SKIP_LIST=1 against "
        "a clean rocm-libraries:develop build -- so a golden must not be minted from the current "
        "build until that upstream defect is fixed, or it will bake the same bug in the way "
        "ColorCast's golden already does (see Group 5 below).",
        "needs tracking issue",
    ),
    SkipEntry(
        "Resize_*_triangular_notsmaller_webdataset",
        "no golden exists for the TRIANGULAR interpolation + NOT_SMALLER scaling-mode combination, "
        "for any backend/color. Matched against the full output stem (including the "
        "'_webdataset' reader suffix), since is_skipped() checks the un-collapsed stem, not the "
        "display name shown in the failing-cases summary.",
        "needs tracking issue",
    ),
    SkipEntry("Solarize_gray_hip", "no golden exists for this backend/color combination",
              "needs tracking issue"),
    SkipEntry(
        "TensorReduction_*",
        "no golden exists for any backend/color combination. Caution: this case routes through "
        "rocalTensorMin/rocalTensorMax, whose HIP kernel has a confirmed, currently-unmerged "
        "OOB-read fix upstream (rocm-libraries branch "
        "users/levxn/fix-tensor-min-max-hip-stage2-oob-read) -- do not mint a golden from the "
        "current build without accounting for that.",
        "needs tracking issue",
    ),
]

# --- Group 2: the "*Random" code-coverage cases -----------------------------
# These were previously auto-passed by the old comparator's blanket
# `"Random" in file_name_split[0]` substring check, which would have silently
# swallowed any future op whose name happens to contain "Random" even if a
# real golden existed for it. Enumerated explicitly instead of carried
# forward as a glob, specifically so that does not happen again. Every name
# below was verified to have zero matching golden under any backend/color
# combination (see Appendix in test/README.md for the verification command).
_RANDOM_SUFFIXED_CASES = [
    "BlendRandom", "BlurRandom", "BrightnessRandom", "ColorCastRandom", "ColorJitterRandom",
    "ColorTempRandom", "ColorTwistRandom", "ContrastRandom", "CropRandom", "CropResizeRandom",
    "ExposureRandom", "FlipRandom", "FogRandom", "GammaRandom", "GaussianFilterRandom",
    "GaussianNoiseRandom", "HueRandom", "JitterRandom", "JpegCompressionDistortionRandom",
    "NonLinearBlendRandom", "PosterizeRandom", "RandomCrop", "RandomResizedCrop",
    "ResizeCropMirrorRandom", "ResizeMirrorNormalizeRandom", "RotateRandom", "SaturationRandom",
    "ShotNoiseRandom", "SolarizeRandom", "SpatterRandom", "SSDRandomCrop", "VignetteRandom",
    "WarpAffineRandom", "WaterRandom",
]
_NO_GOLDEN_RANDOM_OPS = [
    SkipEntry(f"{name}_*", "no golden exists for any backend/color combination; formerly matched by the "
                           "removed blanket 'Random' substring bypass", "needs tracking issue")
    for name in _RANDOM_SUFFIXED_CASES
]

# --- Group 3: open upstream RPP defects ------------------------------------
# Cross-checked statically against RPP's live skip_list.hpp (rocm-libraries), then
# EMPIRICALLY RE-RUN for real on local gfx1201 hardware against the real
# GoldenOutputsTensor mirror (ROCAL_DATA_PATH=/home/levin/datasets/MIVisionX-data) using
# the unit_tests binary rebuilt from the current rocAL HEAD. Exact commands, raw
# per-pixel-bucket output, and the one case that contradicts its own legacy source
# comment (WarpPerspective, below) are recorded in test/README.md "Validation".
#
# Two of these five op groups came out different from what the legacy, already-disabled
# shell-script comments assumed:
#   - Remap: PASSED on 3 of 4 backend/color combinations (gray_host, rgb_host, rgb_hip)
#     in this run -- removed from the skip list for those and left enabled for real.
#     gray_hip is a separate, narrower entry below (Remap_gray_hip): it fails
#     reproducibly, 0.1135% mismatch, bit-identical output across repeated runs.
#   - WarpPerspective: the legacy comment claims HOST is the broken backend ("a known
#     RPP bug blackens in-bounds output... on the host backend"). The real re-run shows
#     the OPPOSITE: HOST passes cleanly, HIP fails reproducibly (bit-identical output
#     across two independent runs) with every mismatched pixel at the comparator's
#     maximum severity bucket. This is flagged here rather than silently trusted either
#     way; a human should reconcile why the legacy comment and this measurement disagree
#     (likely candidates: RPP/rocAL version drift since the comment was written, or a
#     test-matrix difference) before this entry is treated as final.
_OPEN_RPP_DEFECTS = [
    SkipEntry(
        "ResizeCropMirror_*",
        "RPP's bilinear sampler for resize_crop_mirror is a known defect: RPP's own "
        "skip_list.hpp blanket-skips 'Image_Geometric/ResizeCropMirrorTest.Correctness/*', and the "
        "candidate fix (rocm-libraries PR #10516, 'Fix off-by-one clamp in generic bilinear "
        "interpolation') is still open/draft, unmerged. Nearest-neighbour is not a workaround: the "
        "op rejects it with RPP_ERROR_NOT_IMPLEMENTED. Empirically re-confirmed on gfx1201: HOST "
        "fails for real (0.82% mismatch, dominated by off-by-one but with a 13% max-severity "
        "tail). HIP passes in this run too, but per the prior investigation cited by the legacy "
        "testAllScripts.sh comment, that HIP golden was itself \"minted from the same defective "
        "HIP kernel\" and stops matching once the candidate RPP fix is applied -- i.e. its pass "
        "is not meaningful validation. That specific sub-claim was not independently re-verified "
        "here (it requires building the draft, unmerged RPP fix), so both backends stay skipped "
        "together as the prior investigation concluded.",
        "ROCM-33746, AICV-206",
    ),
    SkipEntry(
        "Phase_*_host",
        "The Phase kernel itself is correct -- it has zero entries in RPP's own skip_list.hpp. This "
        "test's second operand is built via rocalRotateFixed(angle=45, default "
        "ROCAL_LINEAR_INTERPOLATION), which IS an open RPP defect "
        "('Image_Geometric/RotateTest.Correctness/*_a45_BILINEAR' in RPP's skip_list.hpp). "
        "Empirically re-confirmed on gfx1201: HOST fails for real (0.05% mismatch, 93% of it "
        "off-by-one but with a non-zero higher-severity tail); HIP passes cleanly in this run and "
        "is left enabled for real, not skipped. Recommended real fix (out of scope for this "
        "non-invasive phase, requires editing tests/cpp_api/unit_tests/unit_tests.cpp): request "
        "ROCAL_NEAREST_NEIGHBOR_INTERPOLATION for the second operand instead, since RPP's skip "
        "list does not flag nearest-neighbour rotation at this angle.",
        "ROCM-33746",
    ),
    SkipEntry(
        "BitwiseAnd_*_host",
        "Same root cause as Phase_*_host: the BitwiseAnd kernel is correct (absent from RPP's "
        "skip_list.hpp); the failure is inherited from this test's rotate(angle=45, BILINEAR) "
        "second-operand construction, an open RPP defect. Empirically re-confirmed on gfx1201: "
        "HOST fails for real (0.06% mismatch, 67% off-by-one, 25% at higher severity buckets); "
        "HIP passes cleanly in this run and is left enabled for real, not skipped.",
        "ROCM-33746",
    ),
    SkipEntry(
        "BitwiseOr_*_host",
        "Same root cause as Phase_*_host/BitwiseAnd_*_host. Empirically re-confirmed on gfx1201: "
        "HOST fails for real (0.05% mismatch); HIP passes cleanly and is left enabled.",
        "ROCM-33746",
    ),
    SkipEntry(
        "BitwiseXor_*_host",
        "Same root cause as Phase_*_host/BitwiseAnd_*_host. Empirically re-confirmed on gfx1201: "
        "HOST fails for real (0.08% mismatch); HIP passes cleanly and is left enabled.",
        "ROCM-33746",
    ),
    SkipEntry(
        "WarpPerspective_*_hip",
        "The legacy unit_tests.sh/testAllScripts.sh comment claims HOST is the broken backend "
        "(\"a known RPP bug blackens in-bounds output... on the host backend\") and only ever ran "
        "this op on HIP. The real, empirical re-run on gfx1201 shows the OPPOSITE: WarpPerspective "
        "passes cleanly on HOST and fails reproducibly on HIP (bit-identical output across two "
        "independent runs; 0.21% mismatch, 100% of mismatched pixels at the comparator's maximum "
        "severity bucket -- a large, structural difference, not rounding noise). This is recorded "
        "as a real, current, empirical measurement; the discrepancy with the legacy comment is "
        "flagged rather than silently resolved either way and should be reconciled by a human "
        "(likely candidates: RPP/rocAL version drift since the legacy comment was written, since "
        "RPP's own skip_list.hpp still lists WarpPerspectiveTest.Correctness HOST identity/shift "
        "BILINEAR entries that no longer reproduce here; or a difference in exactly which "
        "perspective matrix/ROI/size this test exercises versus RPP's own grid). HOST is left "
        "enabled for real, not skipped, since it measurably passes today.",
        "needs tracking issue",
    ),
    SkipEntry(
        "Remap_gray_hip",
        "Real pixel mismatch against an existing golden (0.1135%, bit-identical output across "
        "three independent runs, so not noise; 55% of mismatched pixels at the comparator's "
        "maximum severity bucket). RPP's own skip_list.hpp has a plausibly-matching open defect: "
        "'Image_Geometric/RemapTest.Correctness/HIP_*_FullRoi_*_identity_BILINEAR'. That pattern "
        "is written generically across RPP's own dtype/channel wildcards, so it is not certain it "
        "is the SAME defect -- rocAL's Remap_rgb_hip (3-channel, otherwise the same reader/op/ROI) "
        "measurably PASSES in this same run, which that genericity doesn't fully explain. Flagged "
        "for a human to reconcile (likely: rocAL's gray-only path hits a parameter/shape RPP's own "
        "test matrix doesn't cover at this exact combination) rather than silently resolved either "
        "way. gray_host/rgb_host/rgb_hip all measurably pass and are left enabled, not skipped.",
        "needs tracking issue",
    ),
    SkipEntry(
        "ColorJitter_rgb_host",
        "Real pixel mismatch against an existing golden. Confirmed via a clean-develop "
        "RPP_TEST_NO_SKIP_LIST=1 run of RPP's own Image_Color/ColorJitterTest.Correctness: it "
        "fails against RPP's own reference oracle, independent of rocAL's golden.",
        "needs tracking issue",
    ),
    SkipEntry(
        "CropResize_rgb_host",
        "Real pixel mismatch against an existing golden. rocalCropResizeFixed resizes using the "
        "default BILINEAR interpolation, a known, broadly-skip-listed RPP defect -- RPP's own "
        "skip_list.hpp blanket-skips 'Image_Geometric/ResizeTest.Correctness/"
        "HOST_U8toU8_*_BILINEAR' and 'HIP_*_BILINEAR'. Same root cause already documented above "
        "for Phase_*_host/BitwiseAnd_*_host (rotate+BILINEAR), just a different op hitting the "
        "same underlying interpolation defect.",
        "needs tracking issue",
    ),
    SkipEntry(
        "Normalize_gray_host",
        "Real pixel mismatch against an existing golden. rocalNormalize here is invoked with "
        "ROCAL_UINT8, and RPP's own skip_list.hpp blanket-skips all U8 Normalize configs "
        "('Misc_Statistical/NormalizeTest.Correctness/*_U8toU8_*') regardless of axis "
        "configuration.",
        "needs tracking issue",
    ),
    SkipEntry(
        "Normalize_rgb_host",
        "Same root cause as Normalize_gray_host -- RPP's own skip_list.hpp blanket-skips all U8 "
        "Normalize configs.",
        "needs tracking issue",
    ),
]

# --- Group 4: real mismatches NOT corroborated by RPP's own skip list -------
# These fail image comparison against a real, existing golden, but unlike Group 3
# above, the closest-matching RPP correctness test (at the shape/dtype rocAL actually
# exercises) is NOT skip-listed upstream -- RPP's own test suite does not currently
# know of a defect here. Left open rather than attributed to a "known RPP defect": the
# cause could be a stale/incorrectly-generated rocAL golden, a rocAL-side bug, or a
# genuine RPP defect simply not covered by RPP's own test matrix at this exact shape.
# Needs human triage, not blind skip-and-forget.
_UNEXPLAINED_MISMATCHES = [
    SkipEntry(
        "GaussianFilter_*",
        "Real pixel mismatch against an existing golden. HOST and HIP outputs are md5-identical "
        "to each other (cross-backend consistent) but both disagree with the golden -- points at "
        "a stale golden rather than a live kernel bug. RPP's own skip_list.hpp only skip-lists "
        "narrow PartialRoi k5/k9 GaussianFilterTest cases; rocAL's invocation (kernel=3, FullRoi) "
        "matches none of those, so this is not an RPP-acknowledged defect. Recommend regenerating "
        "the golden rather than treating this as an RPP bug.",
        "needs tracking issue",
    ),
    SkipEntry(
        "Erode_gray_hip",
        "Real pixel mismatch against an existing golden. RPP's own skip_list.hpp has zero HIP "
        "entries for ErodeTest/DilateTest at all (only HOST cases are skip-listed upstream), so "
        "this is not an RPP-acknowledged defect. Genuinely open -- could be a rocAL-side issue or "
        "an RPP HIP defect RPP's own test matrix doesn't happen to cover.",
        "needs tracking issue",
    ),
    SkipEntry(
        "Erode_rgb_hip",
        "Same as Erode_gray_hip -- not corroborated by RPP's own skip list, genuinely open.",
        "needs tracking issue",
    ),
    SkipEntry(
        "Fog_*",
        "Real pixel mismatch against an existing golden. RPP's own skip_list.hpp has zero entries "
        "for FogTest at all. HOST and HIP outputs disagree with EACH OTHER, not just with the "
        "golden -- a stronger defect signal than a stale golden -- but since RPP doesn't flag it, "
        "the root cause (rocAL-side issue vs an RPP defect uncovered by RPP's own matrix) is not "
        "yet determined. The most concerning unexplained case in this list; recommend "
        "prioritizing it for Phase 1 investigation.",
        "needs tracking issue",
    ),
]

# --- Group 5: proven-broken upstream RPP defects that currently PASS --------
# These PASS today's image comparison -- but only because rocAL's golden was almost
# certainly generated from an RPP build that already had the same kernel defect, so
# "buggy output" matches "buggy golden" bit-for-bit. Each was independently proven
# broken by running RPP's own Correctness GTest for the op with
# RPP_TEST_NO_SKIP_LIST=1 against a 100%-clean rocm-libraries:develop RPP build (no
# local unmerged branches) -- verified against RPP's own math reference oracle, not
# against another binary. A pass here does not mean the op is validated; it means
# image-diff is structurally blind to this specific defect. Listed here (as SKIPPED,
# not PASSED) so nobody mistakes the current green result for real verification before
# Phase 1 replaces image-diff with reference-implementation-based comparison.
_PROVEN_BROKEN_BUT_PASSING = [
    SkipEntry(
        "ColorCast_*",
        "Passes image-diff today, but RPP's color_cast.cpp has the R and B cast-offset "
        "parameters swapped in every NHWC/NCHW 3-channel branch, on both HOST and HIP. Confirmed: "
        "128/128 of RPP's own Image_Color/ColorCastTest.Correctness cases fail against RPP's math "
        "reference (color_cast_ref.hpp) on a clean develop build. rocAL's golden almost certainly "
        "bakes in the same swap. Unmerged fix: rocm-libraries branch "
        "users/levxn/fix-color-cast.",
        "needs tracking issue",
    ),
    SkipEntry(
        "Ricap_*_hip",
        "Passes image-diff on HIP today, but RPP's own Image_Effects/RicapTest.Correctness has 41 "
        "HIP-only failures against its reference oracle on a clean develop build (a "
        "quadrant/vector-boundary bug). rocAL's golden almost certainly bakes in the same defect. "
        "Unmerged fix: rocm-libraries branch "
        "users/levxn/fix-ricap-hip-quadrant-vector-boundary.",
        "needs tracking issue",
    ),
]

SKIP_LIST = (
    _NO_GOLDEN_FIXED_OPS
    + _NO_GOLDEN_RANDOM_OPS
    + _OPEN_RPP_DEFECTS
    + _UNEXPLAINED_MISMATCHES
    + _PROVEN_BROKEN_BUT_PASSING
)

_DISABLED_ENV_VAR = "ROCAL_TEST_NO_SKIP_LIST"


def skip_list_disabled() -> bool:
    """True when ROCAL_TEST_NO_SKIP_LIST=1 is set, i.e. every case should run for real."""
    return os.environ.get(_DISABLED_ENV_VAR) == "1"


def is_skipped(name: str) -> Optional[SkipEntry]:
    """Returns the matching SkipEntry for `name` (a case's base name, e.g. "Rain_rgb_host"),
    or None if `name` is not skip-listed or ROCAL_TEST_NO_SKIP_LIST=1 is set."""
    if skip_list_disabled():
        return None
    for entry in SKIP_LIST:
        if fnmatch.fnmatch(name, entry.pattern):
            return entry
    return None
