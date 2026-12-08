# `samples/`

Example/demo applications that show off a piece of rocAL's API, per
`rocal-test-suite-revamp-plan.md` §3.2 ("Move the sample applications to `samples/`, and add one
smoke test asserting each still runs."). **This is an independent, fully-duplicated copy of each
app, not a move**: `tests/cpp_api/<app>/` is left completely untouched (by explicit standing
instruction not to edit the legacy `tests/` tree), so the same 9 apps exist in both places. These
are not correctness tests — see `test/cpp_api/` for the actual op-vs-RPP-oracle GTest suite, and
`test/TESTING.md` for `tests/cpp_api/`'s own legacy pipeline-lifecycle CTest entries (unchanged,
all 23 still registered there, including the 4 `performance_tests*`/`performance_tests_with_depth*`
ones this tree's CTest entries below are prefixed `samples_` to avoid colliding with by name).

Each app below gets a CTest entry registered from [`CMakeLists.txt`](CMakeLists.txt), at one of
two tiers:

## Full-runtime smoke tests

These actually run the built app end to end and check its exit code, because a working input is
already available:

| App | Smoke test | Input |
|---|---|---|
| `performance_tests` | `samples_performance_tests_cpu`/`_gpu` | installed `AMD-tinyDataSet` (same as `tests/cpp_api`'s own, still-registered `performance_tests_cpu`/`_gpu` entries) |
| `performance_tests_with_depth` | `samples_performance_tests_with_depth_cpu`/`_gpu` | same |
| `image_augmentation` | `image_augmentation_smoke` | synthetic JPEG folder, generated at configure time via `test/fixtures/generate_jpeg_folder.py` |
| `external_source` | `external_source_smoke` | same synthetic JPEG folder |

## Build-only smoke tests

These are compiled and linked (`ctest --build-and-test` with no `--test-command`), which is
still a real signal — it catches API drift against `librocal.so` — but they are **not run**,
because each needs an input format this repo has no synthetic generator for yet. Writing those
generators is `rocal-test-suite-revamp-plan.md` §3.5 (Phase 4) scope, not this move's:

| App | Smoke test | Why build-only |
|---|---|---|
| `audio_tests` | `audio_tests_builds` | needs a real audio dataset from `$ROCAL_DATA_PATH`; no synthetic audio generator exists |
| `dataloader` | `dataloader_builds` | needs CIFAR-10 binary files; also already non-functional today (see its own `README.md`) |
| `dataloader_tf` | `dataloader_tf_builds` | needs TFRecord files; also already non-functional today |
| `multiple_dataloaders_test` | `multiple_dataloaders_test_builds` | needs numpy files in NCDHW layout; no generator exists |
| `voxel_augmentations_test` | `voxel_augmentations_test_builds` | needs numpy files in NCDHW layout; no generator exists |

If Phase 4 lands a CIFAR-10/TFRecord/numpy-NCDHW generator later, the corresponding entry above
should move up to the full-runtime table rather than staying build-only forever.

## A note on `cmake/` and `common/`

`cmake/FindOpenCVComponents.cmake` and `common/image_output.h` here are copies of
`tests/cpp_api/cmake/FindOpenCVComponents.cmake` and `tests/cpp_api/common/image_output.h`
(used by `dataloader`, `dataloader_tf`, `external_source`, `image_augmentation`,
`multiple_dataloaders_test`, `performance_tests`, `performance_tests_with_depth` to find OpenCV
and display/save output images). `FindOpenCVComponents.cmake`'s own `rocal_test_enable_opencv()`
function adds `common/` as an include directory relative to its own location
(`${CMAKE_CURRENT_LIST_DIR}/../common`), so the two must stay siblings — both are duplicated
here, rather than shared with the legacy tree, because the legacy tree and this one are
deliberately kept independent (same reasoning as `test/cpp_api/` being fully separate from
`tests/cpp_api/`). If you change one copy, check whether the other needs the same change.
