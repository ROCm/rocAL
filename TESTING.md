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

test/cpp_api/run_unit_tests.sh <device: 0=host/1=hip/2=both> <color: 0=gray/1=rgb/2=both>
test/python_api/run_unit_tests.sh <device: 0=host/1=hip/2=both> <color: 0=gray/1=rgb/2=both>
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

Current entries fall into three groups:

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
| `Remap` | PASSED | PASSED | **No** — passes cleanly on both backends today. Removed from the skip list entirely; enabled for real in both runners. |
| `WarpPerspective` | PASSED | FAILED (0.21% mismatch, 100% of mismatched pixels at max severity; bit-identical across two independent runs, so not noise) | **No, the opposite** — the legacy comment claims HOST is the broken backend. Flagged in the skip-list entry for a human to reconcile (likely RPP/rocAL version drift since the comment was written, or a test-matrix difference), not silently resolved either way. |

`Phase`/`BitwiseAnd/Or/Xor` fail on HOST because their second operand is built via
`rocalRotateFixed(angle=45, default ROCAL_LINEAR_INTERPOLATION)`, and RPP's own
`skip_list.hpp` still lists `RotateTest.Correctness/*_a45_BILINEAR` as an open defect — the
Phase/Bitwise kernels themselves have zero entries in RPP's skip list. The real fix is to request
`ROCAL_NEAREST_NEIGHBOR_INTERPOLATION` for that second operand in `unit_tests.cpp` instead
(RPP's skip list does not flag nearest-neighbour rotation at this angle); that edit is out of
scope for this non-invasive Phase 0 pass and is left as a recommended follow-up.

## What is *not* covered yet

- No new golden images were generated or committed for the ops with zero coverage — the
  authoritative golden dataset (`MIVisionX-data`) is external/SSH-only; this is a fast-follow for
  whoever has write access.
- The `unit_tests.cpp` rotate-interpolation fix described above is not implemented here.
- `tests/` itself is untouched and still has the auto-pass bug; it is not wired into any CI gate
  by this work.
- Reader/loader semantics, the Python iterator paths, and API-contract tests are not covered —
  that is Phases 2-5 of the full revamp plan.
