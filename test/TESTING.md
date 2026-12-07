# Testing rocAL

This describes the current state of rocAL's test suites, what each actually verifies, and how
that is evolving. It is the entry point referenced by the CI gates and by the skip-list policy
used in `test/`.

## Two test trees, two different levels of trust

| | `tests/` | `test/` |
|---|---|---|
| Status | Legacy, frozen as-is | Active, Phase 0 of the test-suite revamp |
| Correctness verdicts | A name-based bypass silently counts several augmentations (`Snow`, `Rain`, `Jitter`, `SNPNoise`, `Fog`, `GaussianNoise`, `ShotNoise`, `Spatter`, and anything containing the substring `"Random"`) as PASSED without ever comparing pixels | No bypass. Every case is either compared for real or is an explicit, documented, ticket-tracked skip (see `test/common/skip_list.py`) |
| An empty/failed run | Reports "0 / 0 passed" and exits 0 | Exits non-zero — a run that verifies nothing is a failure, not a vacuous pass |
| Comparator copies | Two divergent copies (`tests/cpp_api/unit_tests/pixel_comparison/image_comparison.py`, `tests/python_api/image_comparison.py`) | One canonical copy (`test/common/image_comparison.py`) |

**`tests/` is not modified by this work and should not be treated as a reliable correctness
signal until it is migrated or retired.** `test/` is the suite to run and to extend.

This split, and the full seven-phase plan `test/` is Phase 0 of, is described in
`rocal-test-suite-revamp-plan.md`. The short version: Phase 0 makes the suite able to fail
honestly; later phases add a GTest/pytest harness, generated test fixtures, and a reader/loader
conformance matrix. None of that is implemented yet — `test/` today is the Phase 0 scope only:
a single honest comparator, an explicit skip list, and fail-fast driver scripts, reusing the
existing `tests/` test binaries and sources unmodified.

## Running the Phase 0 suite

```bash
export ROCAL_DATA_PATH=<path containing a rocal_data/ directory, e.g. MIVisionX-data>

test/test_scripts/run_cpp_unit_tests.sh <device: 0=host/1=hip/2=both> <color: 0=gray/1=rgb/2=both>
test/test_scripts/run_python_unit_tests.sh <device: 0=host/1=hip/2=both> <color: 0=gray/1=rgb/2=both>
```

Both scripts run `set -e -o pipefail`: a build failure, a crashed test invocation, or any other
non-zero exit aborts the run immediately instead of being silently swallowed until the final
comparison call. Both exit non-zero if any non-skipped case fails, and non-zero if zero cases
were actually verified (empty output, or everything found was skip-listed).

## The skip list

`test/common/skip_list.py` holds glob-pattern entries, each with a reason and a tracking
reference. A skipped case is logged as `SKIPPED: <reason> (<ref>)` and excluded from both the
pass and the fail tally — it is never silently counted as a pass.

Set `ROCAL_TEST_NO_SKIP_LIST=1` to disable all matching and run every case for real. This is the
way to check whether an entry is still deserved (fixing a kernel means deleting its entry, not
leaving it skipped forever) — this is the same convention used by `rocm-libraries`' RPP test
suite (`projects/rpp/utilities/test/src/framework/skip_list.hpp`).

Current entries fall into five groups (see the docstring at the top of `skip_list.py` for the
full (a)-(d) evidentiary standard each group must meet):

1. **No golden exists.** `Rain`, `SNPNoise`, `GaussianNoise`, `ShotNoise`, `Spatter`, `Jitter`,
   and `Snow` (partially — host-only golden exists, see the entry for exact coverage) have no
   matching golden image under `GoldenOutputsTensor` for some or all backend/color combinations.
   These were previously silently auto-passed by the name-based bypass this phase removes.
2. **The `*Random` code-coverage cases.** ~33 cases (`BrightnessRandom`, `RotateRandom`,
   `RandomCrop`, `RandomResizedCrop`, `SSDRandomCrop`, etc.) were previously auto-passed by a
   blanket `"Random" in name` substring check. Each is now an explicit, individually-named entry
   instead of a glob — enumerating them was deliberate, specifically so a *future* op whose name
   happens to contain "Random" is not silently swallowed by the same bug again. All 33 were
   verified to have zero matching golden.
3. **Open upstream RPP defects**, empirically re-verified on real GPU hardware (gfx1201) against
   the real `GoldenOutputsTensor` data, not just carried forward from the legacy comments that
   originally disabled them. See "Validation evidence" below — two of the five op groups came
   out different from what those legacy comments assumed.
4. **Real mismatches NOT corroborated by RPP's own skip list** (`GaussianFilter_*`,
   `Erode_gray_hip`, `Erode_rgb_hip`, `Fog_*`). These fail image comparison against a real golden,
   but the closest-matching RPP `Correctness` GTest at that exact shape/dtype is not itself
   skip-listed upstream — left open for human triage (stale golden vs. rocAL-side bug vs. an RPP
   defect outside RPP's own test matrix) rather than mis-attributed to a "known RPP defect."
5. **Proven-broken-but-currently-passing** (`ColorCast_*`, `Ricap_*_hip`). These PASS image-diff
   today only because rocAL's golden was almost certainly generated from an RPP build that already
   had the same kernel defect baked in. Independently proven broken by running RPP's own
   `Correctness` GTest for that op against RPP's own math reference oracle
   (`RPP_TEST_NO_SKIP_LIST=1` on a clean `rocm-libraries:develop` build) — see skip-list entries
   for the unmerged RPP fix branches. Listed as `SKIPPED`, not left to silently `PASS`, so nobody
   mistakes image-diff's green result for real verification.

## Validation evidence (Phase 0)

Before being written into the skip list, the five op groups that `tests/cpp_api/unit_tests/testAllScripts.sh`
and `tests/python_api/unit_tests.sh` fully disable (commented out of the invocation matrix
entirely, under tickets `ROCM-33746`/`AICV-206`) were re-enabled in `test/`'s runners and run for
real: `unit_tests` was rebuilt from the current rocAL `HEAD` against the installed rocAL/RPP, run
on an AMD Radeon RX 9070 XT (gfx1201) against `ROCAL_DATA_PATH=/home/levin/datasets/MIVisionX-data`,
and compared with `ROCAL_TEST_NO_SKIP_LIST=1` directly against the real `GoldenOutputsTensor`.

| Op | HOST | HIP | Matches legacy comment? |
|---|---|---|---|
| `ResizeCropMirror` | FAILED (0.82% mismatch, 13% at max severity) | PASSED | Yes — HOST fails as the comment says. (HIP's pass is not trusted either, per the comment's own prior investigation that its golden was minted from the same defective kernel; not independently re-verified here, see skip-list entry) |
| `Phase` | FAILED (0.05% mismatch) | PASSED | Yes |
| `BitwiseAnd` | FAILED (0.06% mismatch) | PASSED | Yes |
| `BitwiseOr` | FAILED (0.05% mismatch) | PASSED | Yes |
| `BitwiseXor` | FAILED (0.08% mismatch) | PASSED | Yes |
| `Remap` | PASSED (gray/rgb) | PASSED (rgb) / **FAILED gray_hip** (0.1135% mismatch, 55% of mismatched pixels at max severity; bit-identical across three independent runs, so not noise) | **Partially** — `rgb_hip` passes cleanly as the comment assumed, but `gray_hip` does not. Plausibly RPP's own open `RemapTest.Correctness/HIP_*_FullRoi_*_identity_BILINEAR` defect, though that pattern's genericity across channel counts doesn't fully explain why `rgb_hip` passes; flagged in the skip-list entry (`Remap_gray_hip`) for a human to reconcile, not silently resolved either way. `gray_host`/`rgb_host`/`rgb_hip` are enabled for real, not skipped. |
| `WarpPerspective` | PASSED | FAILED (0.21% mismatch, 100% of mismatched pixels at max severity; bit-identical across two independent runs, so not noise) | **No, the opposite** — the legacy comment claims HOST is the broken backend. Flagged in the skip-list entry for a human to reconcile (likely RPP/rocAL version drift since the comment was written, or a test-matrix difference), not silently resolved either way. |

`Phase`/`BitwiseAnd/Or/Xor` fail on HOST because their second operand is built via
`rocalRotateFixed(angle=45, default ROCAL_LINEAR_INTERPOLATION)`, and RPP's own
`skip_list.hpp` still lists `RotateTest.Correctness/*_a45_BILINEAR` as an open defect — the
Phase/Bitwise kernels themselves have zero entries in RPP's skip list. The real fix is to request
`ROCAL_NEAREST_NEIGHBOR_INTERPOLATION` for that second operand in `unit_tests.cpp` instead
(RPP's skip list does not flag nearest-neighbour rotation at this angle); that edit is out of
scope for this non-invasive Phase 0 pass and is left as a recommended follow-up.

## Closing Phase 0: making `test/test_scripts/run_cpp_unit_tests.sh` actually completable

Running `run_cpp_unit_tests.sh` end-to-end for the first time (previously impossible — see next
section) surfaced two more things, both investigated and resolved before Phase 0 closed:

- **`set -e` abort on `unit_tests.cpp`'s own deliberate "not applicable" exits.** `unit_tests.cpp`
  (left unmodified) intentionally `return -1`s, printing `"Not a valid option! Exiting!"`, for two
  combinations: a set of `test_case`/`reader_type` values when `rgb=0`, and `test_case` 93/94
  (`ColorJitter`/`ColorJitterRandom`) when `gpu=1` (HOST-only op). Under plain `set -e`, the first
  such invocation encountered aborted the whole script before it ever reached later tests or the
  comparator. Fixed by routing every invocation through a `run_unit_test()` wrapper in the script
  that mirrors both guards exactly and skips only those specific combinations, without weakening
  `set -e` for any other, genuine failure.
- **A real, reproducible crash in `Rain`/`ShotNoiseRandom` via the TF classification reader**
  (`rocalGetOneHotImageLabels` throws `RocalException`, "Label ... outside the one hot encoding
  range"). Root-caused, not just worked around: these two invocations (and only these two, among
  every case that reads `tf_classification_path`) pass `one_hot_labels=1`, but the real dataset's
  labels go up to at least 9 — empirically confirmed by raising the value until the crash stopped.
  `tests/python_api/tf_classification_reader.py` already uses `num_classes=1000` for this exact
  same data; `run_cpp_unit_tests.sh` now passes `1000` for both invocations to match, and both run
  cleanly across host/hip and gray/rgb. This is a test-driver parameter bug (same literal value in
  the legacy `testAllScripts.sh`, never caught because that script never checks exit codes) — not
  a rocAL or RPP defect, and not something that needed a skip-list entry.
- **An intermittent, non-reproducible segfault pattern across full-matrix runs.** Four separate
  full `device=2 color=2` runs each hit exactly one real segfault (`rc=139`), but at a
  **different** case each time: `MedianFilter_gray_host`, `CropMirrorNormalize_rgb_hip_webdataset`,
  `ROIResize_gray_hip`, `Crop_rgb_host_numpy`. Every one of these, re-run 5x in isolation, passed
  cleanly every time — none reproduce on their own. The pattern (roughly one crash per ~280-case
  run, at an unpredictable case each time, never in isolation) is more consistent with a
  resource/memory issue that accumulates across many sequential `rocalCreate`/`rocalRelease`
  cycles within one `unit_tests` process than with a defect in any one of these four ops
  specifically. Not added to the skip list — a skip entry names a specific, confirmed case, and
  this isn't one; fabricating an entry for whichever case happened to crash last would misrepresent
  this as "fixed" when it is not. Flagged here as the top open stability item for whoever picks
  this up next: worth investigating whether rocAL (or RPP) leaks or corrupts state across repeated
  pipeline create/destroy cycles in a single process, ideally with a sanitizer-instrumented build.

## What is *not* covered yet

- No new golden images were generated or committed for the ops with zero coverage — the
  authoritative golden dataset (`MIVisionX-data`) is external/SSH-only; this is a fast-follow for
  whoever has write access.
- The `unit_tests.cpp` rotate-interpolation fix described above is not implemented here.
- `tests/` itself is untouched and still has the auto-pass bug; it is not wired into any CI gate
  by this work.
- Reader/loader semantics, the Python iterator paths, and API-contract tests are not covered —
  that is Phases 2-5 of the full revamp plan.
