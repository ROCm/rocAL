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

`tests/` **is not modified by this work and should not be treated as a reliable correctness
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
2. **The** `*Random` **code-coverage cases.** ~33 cases (`BrightnessRandom`, `RotateRandom`,

   `RandomCrop`, `RandomResizedCrop`, `SSDRandomCrop`, etc.) were previously auto-passed by a
    blanket `"Random" in name` substring check. Each is now an explicit, individually-named entry
    instead of a glob — enumerating them was deliberate, specifically so a *future* op whose name
    happens to contain "Random" is not silently swallowed by the same bug again. All 33 were
    verified to have zero matching golden.
3. **Open upstream RPP defects**, empirically re-verified on real GPU hardware (gfx1201) against

   the real `GoldenOutputsTensor` data, not just carried forward from the legacy comments that
    originally disabled them. See "Validation evidence" below — two of the five op groups came
    out different from what those legacy comments assumed.
4. **Real mismatches NOT corroborated by RPP's own skip list** (`GaussianFilter_`*,

   `Erode_gray_hip`, `Erode_rgb_hip`, `Fog_*`). These fail image comparison against a real golden,
    but the closest-matching RPP `Correctness` GTest at that exact shape/dtype is not itself
    skip-listed upstream — left open for human triage (stale golden vs. rocAL-side bug vs. an RPP
    defect outside RPP's own test matrix) rather than mis-attributed to a "known RPP defect."
5. **Proven-broken-but-currently-passing** (`ColorCast_`*, `Ricap_*_hip`). These PASS image-diff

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

- `set -e` **abort on** `unit_tests.cpp`**'s own deliberate "not applicable" exits.** `unit_tests.cpp`
(left unmodified) intentionally `return -1`s, printing `"Not a valid option! Exiting!"`, for two
combinations: a set of `test_case`/`reader_type` values when `rgb=0`, and `test_case` 93/94
(`ColorJitter`/`ColorJitterRandom`) when `gpu=1` (HOST-only op). Under plain `set -e`, the first
such invocation encountered aborted the whole script before it ever reached later tests or the
comparator. Fixed by routing every invocation through a `run_unit_test()` wrapper in the script
that mirrors both guards exactly and skips only those specific combinations, without weakening
`set -e` for any other, genuine failure.
- **A real, reproducible crash in** `Rain`**/**`ShotNoiseRandom` **via the TF classification reader**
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

## `test/cpp_api/` (Phase 1): deferred ops

`test/cpp_api/` (singular, GTest-based — strictly separate from the `tests/`/`test/` trees described
above, which stay plural throughout) ports `unit_tests.cpp`'s switch cases into `TEST_P` suites
with a live RPP-oracle comparison (`DecodeFixture`/`RunOp`/`CallRpp` — see
`test/cpp_api/src/framework/tensor_setup.hpp`) instead of image-diffing against a stored golden. The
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
`test/cpp_api/src/framework/seeded_random.hpp` independently re-derives it: `SeededDrawSequence`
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
`RandomCrop` — each in its own `test/cpp_api/src/tests/augmentations/*/*_test.cpp` (e.g.
`augmentations/geometric/rotate_test.cpp`), named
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

- `Water` **has no pre-existing** `*Fixed` **sibling** — despite this file's older text claiming every
deferred op "has an explicit-parameter `*Fixed` sibling that *is* ported" (true for the other
24), no `water_fixed_test.cpp` (or any `WaterFixed` string) exists anywhere in `test/cpp_api`.
`water_test.cpp` was built directly from `node_water.h`/`.cpp` and RPP's `rppt_water` header,
with no existing sibling to port from or cross-check against; this is noted transparently in
the file's own header comment. It passes cleanly against the oracle on all 4 configs.
- `ColorJitter` **is HOST-only**, same restriction `ColorJitterFixed` already has
(`rocalColorJitterFixed`'s own doc comment: "Supported on the CPU backend only").
- **A genuine, previously-unexercised** `rppt_jitter` **kernel defect** was surfaced by this pass's
randomized `kernel_size` draw landing on an even value (2) — the existing `jitter_fixed_test.cpp`
only ever tried odd values (3, 5). Confirmed as a real kernel defect (not a seeding/harness bug)
by reproducing it byte-for-byte with a literal, non-randomized `kernel_size=2` case. Tracked as
`skip_list.hpp`'s `JitterTest_k2` entry (3 of `JitterTest`'s 4 configs).
- **An open, unresolved observation on `JitterTest`'s 4th config** (`HIP_U8toU8_PKD3`, the one
  `JitterTest_k2` above does *not* cover — that config was believed to pass cleanly when
  `JitterTest_k2` was first characterized): found while re-validating this plan
  (`port_crop_and_randomcrop`), unrelated to `Crop`/`RandomCrop` themselves. Two independent full,
  unfiltered suite runs both failed this exact case with a bit-identical mismatch (72/10368
  elements, `n=1 h=35 w=1..24`, `actual=0` where `expected=140/219/59` — the same "unwritten
  boundary pixel" signature as `JitterTest_k2`). But the case passes cleanly every time run in
  isolation (confirmed 3x standalone, and 3x paired with only the one suite that runs immediately
  before it, `JitterFixedTest`) — it only fails when embedded deep in the full ~91-suite run.
  That rules out a simple two-suite interaction, but the actual mechanism is **not** root-caused:
  it has not been bisected to find a minimal reproducing prefix, and no direct resource evidence
  (HIP memory fragmentation, leaked allocations, `hipMemGetInfo` over the run) has been gathered.
  Plausibly the same general class as the "intermittent, non-reproducible segfault pattern" already
  noted below under "Closing Phase 0" (repeated `rocalCreate`/`rocalRelease` cycles accumulating
  some bad state), but that is an unverified guess by analogy, not a finding. **Deliberately not
  added to `skip_list.hpp`** for the same reason that segfault pattern wasn't: skip-listing this
  exact glob would skip it even in a standalone/filtered run, where it demonstrably passes — that
  would misrepresent a context-dependent failure as an always-wrong case. Flagged here as a real,
  reproducible-under-load open item for whoever picks it up next, not as a closed, understood
  defect.
- **A genuine, previously-unexercised multi-image** `rppt_warp_affine` **kernel defect** was surfaced
by this pass's independent per-image affine coefficients — every pre-existing `*Fixed` test
broadcasts one literal matrix across the whole batch, so a batch whose images carry genuinely
*different* matrices was structurally never tried before. Confirmed as a real defect (not a
seeding/harness bug) by isolating one image's exact drawn matrix into
`warp_affine_fixed_test.cpp` as literal single-image and uniform-batch cases (both pass cleanly)
— the corruption only appears when that matrix co-occurs in a batch with a *different* matrix.
Tracked as `skip_list.hpp`'s `WarpAffineTest_hetero` entry (all 4 `WarpAffineTest` configs, both
HOST and HIP). `WarpAffineTest` is ported and its own seeded-draw logic is correct; this is a
genuine product-side defect, same treatment as `TensorMin`/`TensorMax`'s HIP crash below.
- **A genuine, newly-discovered** `RandomCrop` **HOST-backend defect** was surfaced by this seed's
drawn crop box: `actual` reproducibly comes back with a minority of pixels left at an unwritten
fill value (zero) that the independent `rppt_crop` oracle fills correctly, on HOST only — HIP
matches exactly. Extensively isolated before concluding genuine (ruling out the box's own
geometry, `RandomCropNode` vs `CropNode` as node types, and rejection-sampling attempt count,
in that order — see `skip_list.hpp`'s `RandomCropTest_host` entry for the full isolation
writeup). Tracked there (`RandomCropTest`'s HOST configs, both colors); HIP stays covered.
`RandomCropTest` is ported and its own seeded-draw/rejection-sampling replication logic is
independently confirmed correct (matches HIP's real output exactly).

2 ops remain deferred:

- `Spatter`: `rppt_spatter`'s kernel seeds its own `std::mt19937` from `std::random_device`
internally, with no seed parameter in its signature at all (contrast with
`rppt_salt_and_pepper_noise`/`rppt_gaussian_noise`/`rppt_shot_noise`, which all take an explicit
`Rpp32u seed` and so *are* portable via Option A). There is no seeded sequence for Option A to
replicate, and no public API surface to pin it even if Option B were in scope. Confirmed
empirically before being excluded: all 4 configs failed with large, mutually-inconsistent diffs
that also differed between HOST and HIP runs of *both* "actual" and "expected", proof of genuine
non-determinism rather than a marshalling bug.
- `SSDRandomCrop`**,** `RandomResizedCrop`: no seed exposed, same bucket as `Spatter` above —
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

### Fused-path ops: no `rppt_*`-equivalent gap found

The revamp plan (§3.2, §2.4) calls out a specific risk for this phase: *"A few ops may take a
fused path in rocAL with no single `rppt_*` equivalent (for example fused crop-decode followed by
an op). Those fall back to property assertions or to a composed sequence of `rppt_*` calls —
identify them during Phase 1 and list them in `TESTING.md`."* Every op across all 78
augmentation nodes and all 146 legacy switch cases was checked against this risk, by reading each
op's own node source and (where ported) its test file's actual oracle call. The result: no op
currently needs a property-assertion or composed-`rppt_*`-sequence fallback. The investigation
splits into three groups.

**Group A — genuinely fused in rocAL, but RPP exposes a matching single fused kernel (no gap;
already ported with a plain, single-call oracle, same as every non-fused op):**

- `CropResizeFixed` (case 30) — crop then resize in one rocAL node; oracle is the single call
`rppt_resize_crop_mirror` (see `crop_resize_fixed_test.cpp`'s own header comment, which traces
this through `node_crop_resize.cpp`).
- `ResizeCropMirrorFixed` (case 53) — crop, resize, then optional mirror; oracle is the same
single `rppt_resize_crop_mirror` call (`resize_crop_mirror_fixed_test.cpp`).
- `CropMirrorNormalize`/`CropMirrorNormalizeFixed` (cases 25, 55) — crop then normalize; oracle is
the single call `rppt_crop_mirror_normalize` (`crop_mirror_normalize_test.cpp`).
- `Ricap` — a 4-image composite in one node; oracle is the single call `rppt_ricap`
(`ricap_test.cpp`).
- `CropAndPatch` — reads two source tensors and composites them; oracle is the single call
`rppt_crop_and_patch` (`crop_and_patch_test.cpp`).
- `ROIResize` (case 60) — included for completeness, though it turns out not to be fused at all:
confirmed from `rocal_api_augmentation.cpp`/`node_crop_resize.cpp` that its `roi_pos_x/y` are a
plain pixel offset describing the *source* window, i.e. one call to plain `rppt_resize` with that
window as its ROI (`roi_resize_test.cpp`).

**Group B — the crop-box *selection* step genuinely has no RPP equivalent at all (it is pure
rocAL CPU/metadata logic — RPP only ever receives the already-chosen box), but each op is already
excluded from this slice for a stronger, independent, already-documented reason, so no new
fallback was built for the fusion gap itself:**

- `SSDRandomCrop` (case 54, `rocalSSDRandomCrop`) — `SSDRandomCropNode::update_node()`
(`node_ssd_random_crop.cpp`) selects its crop box via an unbounded retry loop checking IoU against
ground-truth bounding boxes, seeded from a fresh `std::mt19937 gen(rd())` on every call — nothing
to resynchronize against, and bypasses `rocalSetSeed`/`ParameterFactory` entirely. The chosen box
is then handed to a single `vxExtRppCrop` node (one plain RPP crop), so the *pixel* step alone
would be trivially testable — it is the unseeded box-selection step that blocks it.
- `RandomResizedCrop` (case 63, `rocalRandomResizedCrop`) — builds a `RocalRandomCropDecParam`
whose `generate_random_seeds()` calls `ParameterFactory::instance()->generate_seed()`, a separate
`std::random_device`-backed path `rocalSetSeed` never touches.
- Both are already written up in full under "Random-parameter ops" above (see "2 ops remain
deferred" and the paragraphs immediately following it) as structurally non-deterministic — this
note exists only to cross-reference that existing writeup against this plan item, not to repeat
it.

**Group C — the plan's own literal example ("fused crop-decode followed by an op"), confirmed to
be reader/decoder-layer, not an augmentation op, and therefore out of this phase's scope by the
same logic as decode itself:**

- `rocalFusedJpegCrop`/`rocalFusedJpegCropSingleShard` — the crop happens *inside* JPEG decoding
(libjpeg-turbo partial decode, or rocJPEG hardware crop-decode), with no RPP kernel call involved
at any point. Confirmed directly against the legacy driver: both calls appear only in
`tests/cpp_api/unit_tests/unit_tests.cpp`'s `switch(reader_type)` block (lines 263 and 400), never
in the `switch(test_case)` op block — these were never one of the 146 op cases this phase ports,
only a reader-selection option. This is the same "reader semantics move out entirely ... covered
by the conformance matrix in Phase 5" decision `rocal-test-suite-revamp-plan.md` §3.2 already makes
under its own "Readers come out of the op tests here" heading, and the same "decode is only
exercised as plumbing" framing already in `test/cpp_api/src/tests/decoders/README.md` — restated
here because it is, word for word, the plan's own illustrative example for this exact risk.

**Conclusion.** Group A's fused ops already have a correct, single-call RPP oracle and needed no
special treatment beyond what every other op got. Group B's and Group C's gaps are real, but each
is subsumed by an independent, stronger, already-documented exclusion reason (unseeded
non-determinism; out-of-scope reader layer) — so there is nothing left in either bucket that a new
property-assertion or composed-`rppt_*`-sequence oracle would actually unblock today. This closes
the fused-path identification exit criterion for Phase 1 with an explicit negative result, rather
than leaving it as an implicit gap.

### No-RPP-oracle ops: `UniformDistribution`, `NormalDistribution`, `PythonFunction`

Three ops the revamp plan flags as structurally different from every op above: there is no
`rppt_*` kernel for any of them to compare against at all, not merely a parameter that defaults
to a random pick. `UniformDistribution`/`NormalDistribution` *generate* a random scalar as their
entire output (not a pixel buffer perturbed by one), and `PythonFunction` runs an arbitrary
user-supplied callback — neither has, or could have, an independent RPP implementation to call
as an oracle. `test/cpp_api/src/tests/anchors/uniform_distribution_test.cpp`,
`normal_distribution_test.cpp`, and `python_function_smoke_test.cpp` (all three in `anchors/`)
cover them with designs specific to each, described below.

**`UniformDistribution`/`NormalDistribution`: independently replicate the draw, directly compare
against it (not against a downstream effect).** Unlike the 27 Option A ops above,
`UniformDistributionNode`/`NormalDistributionNode` (`node_uniform_distribution.cpp`/
`node_normal_distribution.cpp`) don't go through `ParameterVX<T>` at all: `init()` calls
`ParameterFactory::instance()->get_seed_from_seedsequence()` directly, exactly once, to get a
single `int64_t` seed, then builds a `BatchRNG<std::mt19937>` (`rocal/pipeline/commons.h`) from
it — one independent `std::mt19937` per batch sample, not one shared generator — and draws a real
`std::uniform_real_distribution<float>`/`std::normal_distribution<float>` from each sample's own
generator. `seeded_random.hpp`'s new `BatchRngReplica` mirrors `BatchRNG`'s constructor exactly
(same `std::seed_seq{seed}` → per-sample `uint32_t` slice → per-sample `std::seed_seq`-seeded
`std::mt19937`), and `ReplicateUniformDistributionBatch`/`ReplicateNormalDistributionBatch` draw
from it the same way the real node does. Because the op's output *is* the random value, each
test compares rocAL's actual output directly against this independently-computed value — the
first ops in this suite where the raw draw itself, not just a downstream pixel effect, is what
gets asserted on.

Two rocAL-side API quirks this revealed, both confirmed empirically (not assumed) while writing
these two tests:

- **The `one-batch-skip` quirk**: confirmed (not merely inferred from source) by cross-checking a
  standalone reproduction of the node's literal draw sequence against the real pipeline's actual
  first-batch output. `create_node()` (called once at graph-build time, during `rocalVerify()`)
  draws once per sample, but that pass is never the one observed in any processed output:
  `MasterGraph::output_routine()` calls `update_node_parameters()` → the virtual `update_node()`
  immediately before *every* `_graph->process()` call, including the first
  (`master_graph.cpp`/`node.cpp`). So the values actually captured in batch 1's output are
  `update_node()`'s first-invocation draws, one full pass *after* `create_node()`'s — one draw
  per sample must be discarded first. This is the same "wasted first pass" shape
  `seeded_random.hpp`'s existing `kSkipDraws=1` already documents for `ParameterVX`-based ops,
  just applied per-sample here (`kDistributionSkipDraws`) instead of to one shared generator.
  Confirmed by building and running both tests: with the discard, both ops' replicated values
  agree with rocAL's real output; without it, they don't (verified by temporarily setting
  `skipDraws=0`, which reproduces a *completely* different, unrelated-looking value — not a
  near-miss — ruling out coincidence).
- **`is_output` is dead on both APIs**: `rocalUniformDistribution`/`rocalNormalDistribution`
  (`rocal_api_augmentation.cpp`) always create their output tensor via `create_internal_tensor()`,
  never `create_tensor(info, is_output)` — the one call that actually registers a tensor as a
  graph output. Passing `is_output=true` to either function is silently ignored; `rocalVerify()`
  fails with "No output tensors are there, cannot create the pipeline" if that tensor is the
  pipeline's only one (confirmed by hitting this directly while writing the first version of
  these tests). Every real caller already works around this the same way (e.g.
  `tests/cpp_api/audio_tests/audio_tests.cpp`'s resample cases): chain the draw into a second op
  that does register properly. Both new tests do the same, anchoring through
  `rocalTensorMulScalar(..., scalar=1.0f)` — IEEE-754 float multiplication by 1.0 is always
  exact, so this contributes no rounding of its own.

One more empirical finding shaped the final comparison: a strict byte-exact comparison
(`EXPECT_SCALAR_NEAR(..., kExact)`) initially failed `UniformDistributionTest` by ~1-2 ULPs on
one of two samples, while the other sample and the entire sibling `NormalDistributionTest` passed
bit-exactly. Isolated with a standalone diagnostic binary that reproduces the node's exact draw
sequence outside the test binary entirely: the seed, discard count, and per-sample RNG state are
all independently confirmed correct (the standalone diagnostic's predicted value matches what the
replica computes, and most samples across both ops match rocAL's real output bit-for-bit) — the
remaining few-ULP gap on some samples is cross-translation-unit floating-point rounding
(`std::uniform_real_distribution<float>`'s `a*b+c` rescale is exactly the shape an `fp-contract`/
FMA-fusion decision can round differently depending on the surrounding code each translation unit
happens to generate, even under identical compiler and flags), the same general class
`kRoundingTolerance` (`tolerance.hpp`) already documents for RPP's own kernels. Both tests use
`EXPECT_FLOAT_EQ` per sample (GTest's 4-ULP-tolerant float comparison) rather than a strict byte
comparison for this reason.

Each test also has one extra, non-parameterized `TEST` (`DifferentSeedProducesDifferentDraw`):
runs the real pipeline twice, once at the default seed and once at `kSeed+1`, and asserts the two
real outputs differ. This is independent evidence the mechanism is actually seed-sensitive, not a
restatement of the exact-match test's result — a replication bug that happened to agree with
rocAL only at one specific seed's draw sequence would still pass the exact-match test, but would
not make this a meaningful check on its own; comparing two *real* rocAL runs against each other
here doesn't depend on the replication helper being correct at all.

**`PythonFunction`: thin build-config smoke test only, deferred to a future Python-side phase.**
`PythonFunctionNode` (`node_python_function.cpp`) is compiled only under `#ifdef
ROCAL_PYTHON_FUNCTION`, a CMake option that defaults `OFF` (its own comment: enabling it "leaves
unresolved CPython symbols in librocal.so" unless Python/pybind11 are linked in too). Confirmed
via `nm -D` on this build's installed `librocal.so`: zero `Py_*`/`PyObject`/`PyCallable`/
`rocal_process_python_function` symbols present. `rocalPythonFunction`'s real contract — running
an actual Python callback — is therefore not testable at all on this build; attempting to build a
contract test for it here would be testing nothing.

What *is* testable, and what `python_function_smoke_test.cpp` covers: that `rocalPythonFunction`
fails the way the disabled-build guard is supposed to make it fail. The function's `#else` branch
(compiled on this build) does `THROW("PythonFunction operator is disabled in this build of
rocAL...")`, caught by `ROCAL_HANDLE_EXCEPTION`, surfaced via `rocalGetStatus()`/
`rocalGetErrorMessage()` exactly like every other error in this suite — not a crash, not a silent
no-op returning an unusable tensor. The test asserts the returned tensor is `nullptr`,
`rocalGetStatus()` is not `ROCAL_OK`, and the error message mentions the expected text. If rocAL
is ever rebuilt with `-DROCAL_PYTHON_FUNCTION=ON`, this specific test will start failing (for an
unrelated reason — an invalid placeholder `function_id`, since no real `id(python_function)`
value exists in a C++-only test binary) and will need revisiting for the newly-enabled build;
that failure would not mean rocAL itself regressed. A full contract test belongs to a future
Python-side phase of this revamp, once rocAL is built with Python support and a real interpreter
is available to supply a real callback — out of this plan's scope entirely.

### Excluded for other reasons — not "no oracle yet", these need an API or kernel change

- `Nop` (case 61): `rocalNop`'s own doc comment is explicit about its contract — "A tensor
shaped like the input, with undefined contents." There is nothing to verify by design, and no
RPP oracle to call against anyway (`NopNode` wraps a bare OpenVX `vxNopNode`, not any
`rppt_*` function).
- `Log` (case 92) / `Log1p` (case 62): expose no `output_datatype` parameter at all
(unlike every other op in `rocal_api_augmentation.h`) and are FP32-only internally — a U8
input's log is a tiny float range, which this slice's U8-only `HostTensor`/comparator machinery
(`tensor_setup.hpp`, `compare.hpp`) cannot represent. Needs a float-output `HostTensor` variant
to test at all (a smaller version of the same gap `rppt_tensor_mean`/`stddev` already needed
Wave 6's `ReductionTensor<float>` for).
- `SpatterFixed` (case 91): looks like a normal seeded/deterministic op — same `*Fixed` shape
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
- `TensorSum` (one of the five `rocalTensor*` functions under case 106): `rppt_tensor_sum`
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
force-run; this isn't) — see `test/cpp_api/src/tests/augmentations/statistical/tensor_sum_test.cpp`'s
own unconditional `GTEST_SKIP()` and its header comment for the full writeup. `TensorMin`/`Max`/`Mean`/`StdDev`
(the other four functions under case 106) *are* ported and compared for real against their own
`rppt_tensor_*` oracles; `TensorMin`/`Max` additionally have a confirmed, unrelated HIP-only
kernel/graph crash tracked as a normal `skip_list.hpp` entry (`TensorMinTest`/`TensorMaxTest`,
`HIP_*`) — that one *is* a reproducible wrong-answer-shaped defect (a crash, consistently, same
as `Pixelate_pct100_hip`), just not a buffer-overflow-on-both-sides one like `TensorSum`'s.

None of the above is acted on further here, per the port_remaining_op_switch_cases plan's own
scope (`tests/`'s pre-existing golden-image-based coverage of several of these, e.g. `Snow`,
`Rain`, `SNPNoise`, is unaffected and already described earlier in this file) — this section
exists so the full list is written down once, in one place, rather than silently dropped.

## `test/cpp_api/` (Phase 1): ported legacy CTest entries (pipeline-lifecycle tests)

`tests/cpp_api/CMakeLists.txt` registers 23 CTest entries, each a `--build-and-test` invocation
of a small standalone legacy sample program (`basic_test`, `dataloader_multithread`,
`serialization_test`, `checkpoint_test`/`restore_checkpoint_test`, `unit_tests` under a few
option combinations) that mostly just prints progress and exits 0 on completion — pipeline
*lifecycle* smoke coverage (does an epoch run to completion, does a shard split correctly, does
serialize/deserialize round-trip, does checkpoint/restore resume correctly), as distinct from the
per-op pixel-correctness coverage `test/cpp_api/`'s `DecodeFixture`/`RunOp`/`CallRpp` suites already
provide. Two of the 23 (`unit_tests_cpu/gpu/gray`'s `CropResize` case, `unit_tests_one_hot`)
already carried real assertions; the rest only verified a zero exit code. This pass ports 17 of
the 23 into real, assertion-bearing `TEST`/`TEST_P` cases, reusing none of the legacy sample
programs' source — each is rebuilt against this suite's own `RocalPipeline`/`SkipListTest`/
`PipelineSequenceRunner` framework (`test/cpp_api/src/framework/pipeline_sequence.hpp`), against a
new, dedicated synthetic multi-class fixture (`test/fixtures/generate_jpeg_folder.py --num-classes
--images-per-class`, deliberately not the existing `AMD-tinyDataSet`/256-real-JPEG fixture, to
avoid reintroducing real-photo-decode slowness into lifecycle tests that don't need it).

| Legacy entry | Ported as | What's actually asserted |
|---|---|---|
| `basic_test_cpu/gpu/gray/rgb` | `Pipeline/BasicPipelineTest.FullEpochThenResetRestartsFromBeginning` (4 configs: HOST/HIP x RGB/Gray) | Full epoch yields exactly `kPipelineFixtureTotalImages` samples, every batch's shape/label is valid, `rocalResetLoaders` deterministically restarts the same name sequence from the beginning |
| `basic_test_rocjpeg_gray/rgb` | `Pipeline/BasicPipelineRocJpegTest.FullEpochWithRocJpegDecoder` (2 configs: PKD3/PLN1) | Pipeline builds and completes a full epoch with `ROCAL_DECODER_ROCJPEG` requested, on hardware that offers rocJPEG — see rocJPEG scope note below for why this is narrower than "assert rocJPEG decoded, not TurboJPEG", and for the 64x64 fixture-sizing constraint this needed to pass for real instead of skipping |
| `basic_test_cpu_partial_scale` | `BasicPipelinePartialScaleTest` (single `TEST`) | A steep decode downscale (64x64 decode target vs. source) completes and produces valid output, mirroring the legacy entry's "exercise `tjDecompress2_partial_scale()`" intent at this fixture's scale |
| `dataloader_multithread_cpu/gpu` | `Pipeline/DataloaderMultithreadTest.ShardsPartitionDatasetWithNoOverlap` (2 configs: HOST/HIP) | Two single-shard readers (shard 0 of 2, shard 1 of 2), run concurrently via `std::async`, together see every fixture image exactly once (disjoint `std::set`s whose union equals the reference single-reader run) |
| `serialization_test_cpu/gpu` | `Pipeline/SerializationRoundTripTest.DeserializedPipelineMatchesOriginal` (4 configs: HOST/HIP x PKD3/PLN1) | `rocalSerialize`/`rocalDeserialize` both report `ROCAL_OK`, the deserialized pipeline has exactly 1 output branch, and running the original and the deserialized pipeline for the same iterations produces byte-identical names/labels/pixels — see the serialization-test note below for why this uses `rocalBrightnessFixed`, not legacy's `rocalBrightness` |
| `checkpoint_save` + `checkpoint_restore` | `CheckpointRestoreTest.RestoredPipelineContinuesFromCheckpointedPoint` (single `TEST`, folds both legacy entries into one in-process test) | A reference pipeline's full-epoch sequence; a second ("live") pipeline checkpointed in-memory (`rocalCheckpoint`/`rocalGetSerializedCheckpointString`, no file) partway through, proven undisturbed by continuing past the checkpoint; a third, never-run ("restored") pipeline restored from that same in-memory byte string (standing in for "a new process after a crash") runs to completion and its sequence exactly matches the reference's tail from the checkpoint point onward |
| `unit_tests_one_hot` | `LabelReaderOneHotTest.OneHotRowMatchesIntegerLabel` (single `TEST`) | One-hot row for each sample names the same class as that sample's integer label |
| `unit_tests_cpu/gpu/gray` (`CropResize` case only) | `Pipeline/CropResizeSmokeTest.FullEpochProducesValidOutput` (4 configs: HOST/HIP x PKD3/PLN1) | Smoke-tier only (full epoch completes, shapes/counts/labels valid) — no pixel oracle; see the `CropResize` smoke-tier rationale below |

### `CropResize` smoke-tier rationale

`CropResize` (case 1, `rocalCropResize`) is one of the two ops documented above (in the
"Random-parameter ops" section) whose crop/mirror placement is picked internally with no way for
a caller to pin it — `CropResizeFixed` is the deterministic sibling actually ported with a real
RPP-oracle pixel comparison, in `crop_resize_fixed_test.cpp`. The legacy `unit_tests_cpu/gpu/gray`
CTest entries ran `unit_tests` with `test_case=0` (`CropResize`), so porting *that* entry
specifically means exercising the non-deterministic op, which this suite has no oracle-replication
story for the same reason `Spatter`/`SSDRandomCrop`/`RandomResizedCrop` don't (no exposed seed to
independently redraw against). `CropResizeSmokeTest` therefore checks only what a lifecycle test
can check without an oracle — the pipeline runs end to end and produces structurally valid
output — leaving pixel-level correctness to `CropResizeFixedTest`'s existing real comparison.

### rocJPEG runtime-skip rationale

`BasicPipelineRocJpegTest` has two independent skip conditions. Only the first is expected to
actually trigger today; neither is a hard failure if it does:

1. **Construction-time**: if `rocalJpegFileSourceSingleShard`/equivalent reports non-`ROCAL_OK`
   when asked for `ROCAL_DECODER_ROCJPEG`, that means this build/machine doesn't offer rocJPEG at
   all — mirrors the legacy CMakeLists.txt's own compile-time `if(rocjpeg_FOUND)` gate, evaluated
   at runtime since `test/cpp_api/` has no equivalent configure-time rocJPEG detection.
2. **Run-time**: construction can report `ROCAL_OK` (rocJPEG is present and wired up) while
   `rocalRun` itself throws `"All images in the rocJpeg sub-batch failed decoding"`. This was
   first seen (deterministically, 3/3 runs, both `PKD3`/`PLN1`) when the pipeline fixture was
   48x36, and **root-caused to a specific, confirmed line of rocAL's own code**, not left as a
   guess: `HWRocJpegDecoder::decode_info()`
   (`rocAL/source/decoders/image/rocjpeg_decoder.cpp`) unconditionally returns
   `Status::CONTENT_DECODE_FAILED` — before ever attempting a hardware decode — for any image
   with width or height under 64 pixels:
   ```cpp
   if (widths[0] < 64 || heights[0] < 64) {
       return Status::CONTENT_DECODE_FAILED;
   }
   ```
   A first pass at this diagnosis incorrectly guessed the cause was the fixture's 4:4:4 chroma
   subsampling; that guess has been corrected after reading rocJPEG's own API header
   (`rocjpeg.h`) and rocAL's `GetChannelPitchAndSizes()`, both of which treat `ROCJPEG_CSS_444`
   as a fully supported, first-class mode with dedicated buffer-layout logic — rocAL's rocJPEG
   wrapper only actually rejects `ROCJPEG_CSS_411`/`ROCJPEG_CSS_UNKNOWN`. The pipeline fixture
   (`ROCAL_CPP_TEST_PIPELINE_FIXTURE_WIDTH/HEIGHT` in `test/cpp_api/CMakeLists.txt`) is now sized at
   64x64, exactly clearing this floor, so this skip condition is not expected to trigger in
   practice — it is kept as a defensive fallback (e.g. for a future contributor who shrinks the
   fixture back down without noticing this constraint), still reported as `GTEST_SKIP()` with
   the exception message attached rather than a hard failure, since a image-size floor enforced
   by rocAL's own decoder wrapper — most plausibly reflecting a real minimum-resolution
   constraint of the underlying VCN hardware JPEG decode block, though that specific hardware
   rationale is inferred from context rather than confirmed against an AMD hardware spec — is a
   fixture-sizing concern, not a pipeline-logic defect this test exists to diagnose.

### Out of scope

- **`performance_tests_cpu/gpu` + `performance_tests_with_depth_cpu/gpu`** (4 entries): these are
  throughput benchmarks (iterate N batches, report images/sec), not correctness tests — nothing
  about "pass/fail" applies to them the way it does the other 19. Left for the master revamp
  plan's `samples/`-bucket scope (§2.1) rather than ported here as pass/fail `TEST`s.
- **`video_tests_ffmpeg` + `video_tests_rocdecode`** (2 entries): video reader coverage is
  deferred to the master revamp plan's §3.8 (reader/loader conformance matrix, Phase 2+), not
  part of this pipeline-lifecycle pass.

### Validation

Both new fixtures/tests were run against the full `test/cpp_api/` binary (99 CTest suites: 91
pre-existing op-correctness suites + 8 new pipeline-lifecycle suites, 19 test cases) three times
in full (once at the fixture's original 48x36 size, twice more after the 64x64 fix below) and
3x filtered-standalone. **All 19 new cases pass outright** on every post-fix run — including
`BasicPipelineRocJpegTest`'s 2 configs, which genuinely exercise the rocJPEG hardware decoder
end to end rather than skip (511 tests: 469 OK, 41 SKIPPED, vs. 467 OK/43 SKIPPED before the
fixture-size fix — exactly the expected +2 OK/-2 SKIPPED shift, nothing else moved). No new
failures were introduced in the pre-existing 91 suites. The one failure seen in every full-suite
run (`Image_Effects/JitterTest.MatchesSeededDraw/HIP_U8toU8_PKD3_FullRoi_2x36x48`) is the
pre-existing, already-documented open item described two sections up ("An open, unresolved
observation on `JitterTest`'s 4th config") — reproduces only embedded in a full run, passes
standalone, unrelated to and unaffected by this pass's additions. No genuine rocAL defects were
found while porting these 17 entries; the real bugs this pass did surface were all on the
test/fixture side, caught and fixed before being mistaken for product defects (per this file's
own failure-triage standard):

- A fixture filename-collision bug in `generate_jpeg_folder.py`'s multi-class mode (filenames
  repeated across class subfolders, collapsing distinct samples' names together).
- An unseeded-RNG mismatch in the first draft of `SerializationRoundTripTest` (fixed by
  switching to `rocalBrightnessFixed`, see the table above).
- `BasicPipelineRocJpegTest` initially failed (not skipped) at the fixture's original 48x36 size,
  with `rocalRun` throwing `"All images in the rocJpeg sub-batch failed decoding"`. Root-caused
  by reading `HWRocJpegDecoder::decode_info()` directly: rocAL's own rocJPEG decoder wrapper
  unconditionally rejects any image under 64x64 in either dimension before attempting hardware
  decode (see the rocJPEG runtime-skip rationale above for the exact code and the corrected
  diagnosis — an earlier pass of this investigation incorrectly suspected 4:4:4 chroma
  subsampling instead). Fixed by sizing the pipeline fixture at 64x64
  (`ROCAL_CPP_TEST_PIPELINE_FIXTURE_WIDTH/HEIGHT` in `test/cpp_api/CMakeLists.txt`), confirmed by
  re-running: the test now passes for real on 3 standalone reruns and 2 full-suite runs, with no
  skip triggered.

## `test/cpp_api/` (Phase 1): test coverage for 3 non-RPP ops

`uniform_distribution_test.cpp`, `normal_distribution_test.cpp`, and
`python_function_smoke_test.cpp` cover the 3 ops flagged above ("No-RPP-oracle ops") as having no
`rppt_*` oracle at all. See that section for the full design writeup (independent-replication
comparison for the two distribution ops, build-config smoke test for `PythonFunction`) and the
two rocAL-side API quirks (`is_output` dead on both distribution APIs; the one-batch-skip draw
quirk) this pass confirmed empirically rather than assumed from source alone.

### Validation

New: 7 test cases across 5 new GTest suites (`UniformDistributionTest` and
`Random_Distribution/UniformDistributionTest/{HOST,HIP}`, same split for `NormalDistributionTest`,
plus `PythonFunctionSmokeTest`). Run 3x standalone (`--gtest_filter=*UniformDistributionTest*:
*NormalDistributionTest*:*PythonFunctionSmokeTest*`): all 7 pass on every run, including both
`MatchesSeededDraw/HOST` and `/HIP` for each distribution op and both `DifferentSeedProducesDifferentDraw`
sanity checks — confirming the one-batch-skip discard count empirically (verified directly: a
temporary `skipDraws=0` reproduces a completely different, unrelated-looking value rather than a
near-miss, ruling out coincidence) rather than trusting it from source-reading alone.

Full suite run twice (104 CTest suites, 518 tests total, up from 99 suites/511 tests before this
pass — the +5 suites/+7 tests delta is exactly this pass's additions): both runs report identical
**476 OK, 41 SKIPPED, 1 FAILED** — the same pre-existing `Image_Effects/JitterTest.
MatchesSeededDraw/HIP_U8toU8_PKD3_FullRoi_2x36x48` flake documented above (reproduces only
embedded in a full run, passes standalone, unrelated to and unaffected by this pass). All 7 new
cases pass on both full-suite runs. No regressions in the pre-existing 511 tests.

One test-design finding surfaced only during this validation, not anticipated going in: a strict
byte-exact comparison initially failed `UniformDistributionTest.MatchesSeededDraw` on 1 of 2
samples by ~1-2 ULPs (confirmed, via a standalone diagnostic reproducing the node's exact draw
sequence outside the test binary, to be cross-translation-unit floating-point rounding rather
than a seeding/logic bug — see the design section above for the full writeup). Fixed by switching
both distribution tests' primary assertion from `EXPECT_SCALAR_NEAR(..., kExact)` to
`EXPECT_FLOAT_EQ` per sample, which is what the governing plan specified from the start.
