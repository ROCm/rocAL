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

## Closing Phase 0: making `test/cpp_api/run_unit_tests.sh` actually completable

Running `run_unit_tests.sh` end-to-end for the first time (previously impossible — see next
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
  same data; `run_unit_tests.sh` now passes `1000` for both invocations to match, and both run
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

## `test/cpp/` (Phase 1): deferred ops

`test/cpp/` (singular, GTest-based — strictly separate from the `tests/`/`test/` trees described
above, which stay plural throughout) ports `unit_tests.cpp`'s switch cases into `TEST_P` suites
with a live RPP-oracle comparison (`DecodeFixture`/`RunOp`/`CallRpp` — see
`test/cpp/src/framework/tensor_setup.hpp`) instead of image-diffing against a stored golden. The
"port remaining op switch cases" and "random ops Option A" passes ported everything except the
items below, each deliberately left out for a reason specific to its group — not silently
dropped.

### Random-parameter ops

Of `unit_tests.cpp`'s original 29 random-parameter cases (calls that default a parameter to
`NULL`, or otherwise pick one internally at random every run, with no way for a caller to pin it
to a specific value), 27 are now ported and compared for real against a live RPP oracle, via a
second oracle-construction strategy (Option A, below) layered on top of the `DecodeFixture`/
`RunOp`/`CallRpp` machinery the rest of this suite already uses. 2 remain deferred.

**Option A: independently replicate the seeded draw inside the test, instead of reading it back
from rocAL.** `rocalSetSeed(0)` is already the default (`master_graph.cpp`), so every one of these
27 ops' `ParameterVX<T>` members draws from a deterministic `std::mt19937` stream seeded via
`std::seed_seq{0}` — the exact same construction `ParameterFactory::set_seed()` performs. Rather
than add a way to read that drawn value back out of rocAL's internals (**Option B**, rejected),
`test/cpp/src/framework/seeded_random.hpp` independently re-derives it: `SeededDrawSequence`
replicates `std::seed_seq{seed}` → `ss.generate(...)` to reproduce the same per-`ParameterVX`
sub-seeds `get_seed_from_seedsequence()` hands out, in construction order, and
`ReplicateUniformDrawArray<T>` replicates `UniformRand<T>`'s own rescale formula on a fresh
`std::mt19937(subSeed)` to reproduce the exact value rocAL's real graph used for each batch
sample. Each test then feeds that independently-recomputed value into the oracle's `rppt_*` call
and compares it against the real `rocal*` call's (`param=nullptr`) actual output — same oracle
comparison shape as every `*Fixed` test, just with the "fixed" value computed instead of
hand-picked. Option B was rejected because it would require either reaching into rocAL's private
internals from the test binary (breaking the public-API-only boundary this suite keeps
everywhere else) or adding new public API surface to rocAL purely to serve a test need — both
out of scope for a test-only change. Option A stays entirely inside the test and needs nothing
from rocAL beyond the already-public `rocalSetSeed`.

The 27 ops ported this way: `Rotate`, `ColorTemp`, `Vignette`, `Exposure`, `Hue`, `Saturation`,
`NonLinearBlend`, `GaussianFilter`, `Posterize`, `Solarize`, `ColorCast`,
`JpegCompressionDistortion`, `Blend`, `ShotNoise`, `Rain`, `Jitter`, `Fog`, `Brightness`,
`GaussianNoise`, `Snow`, `ColorJitter`, `ColorTwist`, `SnPNoise`, `WarpAffine`, `Water`, `Crop`,
`RandomCrop` — each in its own `test/cpp/src/tests/*_test.cpp` (e.g. `rotate_test.cpp`), named
`*Test.MatchesSeededDraw` to distinguish it from its `*Fixed` sibling's `*FixedTest.Correctness`.

`Crop` and `RandomCrop` were ported in a later follow-on pass than the other 25, once it became
clear they don't actually belong in the same bucket as `SSDRandomCrop`/`RandomResizedCrop` below
(see that section) — both use `n=1`-image batch configs rather than this suite's usual
`kDefaultSize` (2 images), since their crop width/height are drawn independently per image, and
`CallRpp`'s single shared ROI/destination-size overload only supports one crop box per
comparison; see `crop_test.cpp`/`random_crop_test.cpp`'s own header comments for the full
`n=1` rationale and `RandomCrop`'s rejection-sampling replication (a new `SeededUniformStream<T>`
primitive in `seeded_random.hpp`, for the variable-length draw sequence a fixed-`batchSize`
`ReplicateUniformDrawArray` can't express). Both also needed a framework fix neither of the other
25 did: `rocalCrop`/`rocalRandomCrop`'s (non-`Fixed`) output tensor is never resized to the
computed crop box (unlike `rocalCropFixed`/`rocalCropResizeFixed`), so the real output comes back
padded to the full decode size with the actual crop content only in its top-left corner —
`tensor_setup.hpp`'s new `ExtractTopLeft` helper pulls that sub-rectangle out before comparing.

A few things this pass found or confirmed along the way, beyond just porting the 27:

- **`Water` has no pre-existing `*Fixed` sibling** — despite this file's older text claiming every
  deferred op "has an explicit-parameter `*Fixed` sibling that *is* ported" (true for the other
  24), no `water_fixed_test.cpp` (or any `WaterFixed` string) exists anywhere in `test/cpp`.
  `water_test.cpp` was built directly from `node_water.h`/`.cpp` and RPP's `rppt_water` header,
  with no existing sibling to port from or cross-check against; this is noted transparently in
  the file's own header comment. It passes cleanly against the oracle on all 4 configs.
- **`ColorJitter` is HOST-only**, same restriction `ColorJitterFixed` already has
  (`rocalColorJitterFixed`'s own doc comment: "Supported on the CPU backend only").
- **A genuine, previously-unexercised `rppt_jitter` kernel defect** was surfaced by this pass's
  randomized `kernel_size` draw landing on an even value (2) — the existing `jitter_fixed_test.cpp`
  only ever tried odd values (3, 5). Confirmed as a real kernel defect (not a seeding/harness bug)
  by reproducing it byte-for-byte with a literal, non-randomized `kernel_size=2` case. Tracked as
  `skip_list.hpp`'s `JitterTest_k2` entry (3 of `JitterTest`'s 4 configs).
- **A genuine, previously-unexercised multi-image `rppt_warp_affine` kernel defect** was surfaced
  by this pass's independent per-image affine coefficients — every pre-existing `*Fixed` test
  broadcasts one literal matrix across the whole batch, so a batch whose images carry genuinely
  *different* matrices was structurally never tried before. Confirmed as a real defect (not a
  seeding/harness bug) by isolating one image's exact drawn matrix into
  `warp_affine_fixed_test.cpp` as literal single-image and uniform-batch cases (both pass cleanly)
  — the corruption only appears when that matrix co-occurs in a batch with a *different* matrix.
  Tracked as `skip_list.hpp`'s `WarpAffineTest_hetero` entry (all 4 `WarpAffineTest` configs, both
  HOST and HIP). `WarpAffineTest` is ported and its own seeded-draw logic is correct; this is a
  genuine product-side defect, same treatment as `TensorMin`/`TensorMax`'s HIP crash below.
- **A genuine, newly-discovered `RandomCrop` HOST-backend defect** was surfaced by this seed's
  drawn crop box: `actual` reproducibly comes back with a minority of pixels left at an unwritten
  fill value (zero) that the independent `rppt_crop` oracle fills correctly, on HOST only — HIP
  matches exactly. Extensively isolated before concluding genuine (ruling out the box's own
  geometry, `RandomCropNode` vs `CropNode` as node types, and rejection-sampling attempt count,
  in that order — see `skip_list.hpp`'s `RandomCropTest_host` entry for the full isolation
  writeup). Tracked there (`RandomCropTest`'s HOST configs, both colors); HIP stays covered.
  `RandomCropTest` is ported and its own seeded-draw/rejection-sampling replication logic is
  independently confirmed correct (matches HIP's real output exactly).

2 ops remain deferred:

- **`Spatter`**: `rppt_spatter`'s kernel seeds its own `std::mt19937` from `std::random_device`
  internally, with no seed parameter in its signature at all (contrast with
  `rppt_salt_and_pepper_noise`/`rppt_gaussian_noise`/`rppt_shot_noise`, which all take an explicit
  `Rpp32u seed` and so *are* portable via Option A). There is no seeded sequence for Option A to
  replicate, and no public API surface to pin it even if Option B were in scope. Confirmed
  empirically before being excluded: all 4 configs failed with large, mutually-inconsistent diffs
  that also differed between HOST and HIP runs of *both* "actual" and "expected", proof of genuine
  non-determinism rather than a marshalling bug.
- **`SSDRandomCrop`, `RandomResizedCrop`**: no seed exposed, same bucket as `Spatter` above —
  confirmed by reading each one's own seeding path directly, not assumed from a shared base class
  (an earlier pass of this investigation incorrectly assumed both belonged in the same bucket as
  `Crop`/`RandomCrop` above, since all four superficially route through "the crop param
  machinery"; that assumption didn't survive reading the actual source and is corrected here):
  - `SSDRandomCropNode::update_node()` (`node_ssd_random_crop.cpp`) builds a fresh
    `std::mt19937 gen(rd())` from `std::random_device` on *every call*, completely bypassing
    `rocalSetSeed`/`ParameterFactory`'s seeded sequence — there is nothing for `SeededDrawSequence`
    to replicate. It also runs an unbounded `while(true)` retry loop gated on ground-truth
    bounding-box IoU checks, not the fixed-attempt-count pattern `RandomCrop` uses.
  - `RandomResizedCrop` (`rocalRandomResizedCrop`) does *not* actually go through
    `RocalRandomCropParam` the way `RandomCrop` does, despite the similar name — it builds a
    `RocalRandomCropDecParam` (`parameter_random_crop_decoder.cpp`) instead, whose
    `generate_random_seeds()` calls `ParameterFactory::instance()->generate_seed()`
    (`parameter_factory.cpp`: `std::random_device rd; _seed = rd();`), a completely separate,
    `std::random_device`-backed seed path that `rocalSetSeed` never touches (confirmed directly:
    `rocalSetSeed` only ever calls `ParameterFactory::set_seed()`, never `generate_seed()`).

  Both are structurally non-deterministic the same way `Spatter` is, for an unrelated reason in
  each case (bypassed-seed vs separate-seed-path) — not a fixed-vs-variable-draw-count problem,
  which turned out to be a solvable harness problem (`RandomCrop` above), not a blocker.

Two more turned out to belong in this same bucket despite initially looking in-scope — their
`resize_w`/`resize_h`-only call signature doesn't advertise randomness the way `angle = NULL`
etc. do, but their crop/mirror placement is picked internally all the same (confirmed directly
from `unit_tests.cpp`); their own `Fixed` siblings, which take explicit placement parameters, are
ported instead:

- `CropResize` (case 1, `rocalCropResize`) — `CropResizeFixed` (case 30) is ported instead.
- `ResizeCropMirror` (case 27, `rocalResizeCropMirror`) — `ResizeCropMirrorFixed` (case 53) is
  ported instead.

### Excluded for other reasons — not "no oracle yet", these need an API or kernel change

- **`Nop`** (case 61): `rocalNop`'s own doc comment is explicit about its contract — "A tensor
  shaped like the input, with undefined contents." There is nothing to verify by design, and no
  RPP oracle to call against anyway (`NopNode` wraps a bare OpenVX `vxNopNode`, not any
  `rppt_*` function).
- **`Log`** (case 92) / **`Log1p`** (case 62): expose no `output_datatype` parameter at all
  (unlike every other op in `rocal_api_augmentation.h`) and are FP32-only internally — a U8
  input's log is a tiny float range, which this slice's U8-only `HostTensor`/comparator machinery
  (`tensor_setup.hpp`, `compare.hpp`) cannot represent. Needs a float-output `HostTensor` variant
  to test at all (a smaller version of the same gap `rppt_tensor_mean`/`stddev` already needed
  Wave 6's `ReductionTensor<float>` for).
- **`SpatterFixed`** (case 91): looks like a normal seeded/deterministic op — same `*Fixed` shape
  as its Wave 5 siblings (`SnPNoiseFixed`, `GaussianNoiseFixed`, `ShotNoiseFixed`) — but isn't.
  Confirmed via `rpp/src/modules/tensor/cpu/kernel/spatter.cpp`: `rppt_spatter`'s kernel seeds its
  own `std::mt19937` from `std::random_device` internally, with no seed parameter anywhere in its
  signature (contrast with `rppt_salt_and_pepper_noise`/`rppt_gaussian_noise`/`rppt_shot_noise`,
  which all take an explicit `Rpp32u seed`). Two independent calls — rocAL's real graph output vs.
  this oracle's direct call — can therefore never be synchronized; confirmed empirically before
  being removed from this slice: all 4 configs failed with large, mutually-inconsistent diffs
  that also differed between HOST and HIP runs of *both* "actual" and "expected", proof of genuine
  non-determinism rather than a marshalling bug. Not a `skip_list.hpp` entry — that mechanism is
  for reproducible wrong answers, safe to force-run via `ROCAL_TEST_NO_SKIP_LIST=1`; there is no
  fixed answer here to reproduce. Needs an upstream RPP API change (an exposed seed parameter)
  before this op can be tested this way at all.
- **`TensorSum`** (one of the five `rocalTensor*` functions under case 106): `rppt_tensor_sum`
  always writes 8-byte `Rpp64u` values into its destination array for a U8 source (confirmed in
  `rpp/src/modules/tensor/rppt_tensor_statistical_operations.cpp`'s dispatch), but
  `RocalTensorOutputType` (`rocal_api_types.h`) tops out at 4-byte types (FP32/UINT32/INT32) —
  there is no 64-bit option. Any output_datatype rocAL can be asked to allocate for this op is
  therefore half the size RPP actually writes into it: a real 2x buffer overflow if this result
  is ever fetched (`is_output=true`), not merely a wrong-value defect — and this is true on *both*
  sides of what this slice's usual comparison would be, including this oracle's own
  `CallRppReduction` helper, not just rocAL's real graph. Confirmed via `grep` that
  `unit_tests.cpp`'s case 106 (the only call site for `rocalTensorSum` in the whole repo) always
  passes `is_output=false`, so this was never actually exercised before. Not safe to route through
  `skip_list.hpp`'s usual `ROCAL_TEST_NO_SKIP_LIST` escape hatch (that's meant to be safe to
  force-run; this isn't) — see `test/cpp/src/tests/tensor_sum_test.cpp`'s own unconditional
  `GTEST_SKIP()` and its header comment for the full writeup. `TensorMin`/`Max`/`Mean`/`StdDev`
  (the other four functions under case 106) *are* ported and compared for real against their own
  `rppt_tensor_*` oracles; `TensorMin`/`Max` additionally have a confirmed, unrelated HIP-only
  kernel/graph crash tracked as a normal `skip_list.hpp` entry (`TensorMinTest`/`TensorMaxTest`,
  `HIP_*`) — that one *is* a reproducible wrong-answer-shaped defect (a crash, consistently, same
  as `Pixelate_pct100_hip`), just not a buffer-overflow-on-both-sides one like `TensorSum`'s.

None of the above is acted on further here, per the port_remaining_op_switch_cases plan's own
scope (`tests/`'s pre-existing golden-image-based coverage of several of these, e.g. `Snow`,
`Rain`, `SNPNoise`, is unaffected and already described earlier in this file) — this section
exists so the full list is written down once, in one place, rather than silently dropped.
