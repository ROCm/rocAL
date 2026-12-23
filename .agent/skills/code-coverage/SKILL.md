---
name: code-coverage
description: Build rocAL with LLVM source-based coverage, run the ctest suites and the coverage_extended tests on the CPU and HIP backends, and report line and function coverage (CPU+HIP union), and reproduce the documented numbers (85.26% lines / 93.64% functions union). Use when asked to measure, reproduce, compare or raise rocAL code coverage.
---

# rocAL code coverage

Measures host-side coverage of `librocal.so`, the video plugin and `rocal_pybind` with `llvm-cov`.
rocAL picks CPU or HIP at build time (`-DBACKEND=`), so each backend is built and measured on its own and
`04_report.sh` unions the two (a line or function counts as covered if either backend hit it).
HIP device kernels are not instrumented (host pass only, `-Xarch_host`). No library source is changed by
the coverage work; everything lives under `tests/` and this skill.

## Numbers to reproduce

Measured on branch `qa/coverage-scripts` (the `coverage_extended` tests with the `known_defect` cases, on top of commit `10ad7645`), Ubuntu, TheRock ROCm
10.1.0 tarball, AMD Radeon RX 9070 XT (`gfx1201`, HIP device 0 and 1 are both used), objects = `librocal.so`, the video plugin and
`rocal_pybind` (test sources excluded). Produced by one fresh run of `scripts/run_all.sh both` in a new work directory (2026-12-23).

| Build | What ran | Lines | Functions | Regions | Branches |
|---|---|---|---|---|---|
| CPU | ctest + coverage_extended + python, CPU backend | 85.73% (23,057 / 26,894) | 86.00% (2,089 / 2,429) | 78.16% | 66.79% |
| HIP | same, HIP backend | 85.89% (24,310 / 28,304) | 86.04% (2,139 / 2,486) | 77.81% | 66.48% |
| **CPU + HIP** | both backends merged per file and function name | **85.22%** (23,233 / 27,262) | **93.26%** (6,031 / 6,467) | n/a | n/a |

The reports are `coverage-cpu.txt`, `coverage-hip.txt` and `coverage-union.txt` in `$COV_OUT/report/`.
Reachable function coverage (`unreachable.py`, excludes rocJPEG/rocDecode, hipFile and dead code): **93.66%** (6,031 / 6,439).
The union function figure counts every instantiation once across both backends, so it is higher than either per-backend `llvm-cov` number.
**100% functions is not reachable without library changes** (see Known limits; 436 zero-hit functions, listed in `$COV_OUT/report/zero-hit-functions.txt`).

Expected test results behind those numbers:

| Suite | Backend | Result |
|---|---|---|
| ctest `tests/cpp_api` | CPU | 49 / 49 pass |
| ctest `tests/cpp_api` | HIP | 72 / 72 pass (`serialization_test_gpu` segfaulted in an earlier run, so it is flaky) |
| ctest `tests/pybind` | CPU / HIP | 10 / 10 and 12 / 12 pass |
| `coverage_extended_*` C++ sections | CPU | 7 / 7 pass |
| `coverage_extended_*` C++ sections | HIP | 13 / 13 pass (`coverage_extended_meta_dev0` segfaulted once in an earlier run, passed 3 of 3 reruns) |
| `coverage_extended_py_{cpu,gpu}` | CPU / HIP | 1 / 1 and 2 / 2 pass (0 scenarios failed) |
| `known_defect` cases (5) | CPU / HIP, device 0 | all print `KNOWN` (no `FIXED`); skipped on device 1 |
| `unit_tests.sh` python matrix (step 3b, optional, not part of this run) | both | 15 of 227 golden-image cases fail (pre-existing, several goldens are missing) |

The reference run exited 0. Two flaky failures were seen in earlier runs (the two noted above); a flaky failure makes `run_all.sh` exit 1 but the numbers are still produced.
Wall times of that run: HIP `cpp_api` ctest 16 min, CPU 8 min, coverage_extended 2 min (HIP) and 1 min (CPU), report seconds;
about 30 min end to end including both builds.

Some tests use random inputs, so expect a few lines of difference between runs. Treat the table as the reference for that commit.

Pinned inputs: rocAL `qa/coverage-scripts` @ `10ad7645` plus the `known_defect` change, `ROCM_PATH=$HOME/rocm/therock-tarball-10.1.0/install`, MIVisionX-data as `ROCAL_DATA_PATH`
(no `ROCAL_CIFAR10_PATH`).

## Prerequisites

- Linux with a ROCm install that has `amdclang++`, `llvm-cov`, `llvm-profdata` (use the ROCm llvm: other versions give a raw-profile
  version mismatch) and a **working GPU** (`/dev/kfd`, `rocminfo` lists it, user in the `render` group) for the HIP build.
- `ROCAL_DATA_PATH` pointing at a MIVisionX-data checkout; `python3` with numpy; cmake >= 3.10; MIVisionX installed under `ROCM_PATH`.
- `scripts/00_check_env.sh` verifies the tools, the data and numpy before anything is built.
- Keep the work on a disk with tens of GB free (the two instrumented build trees are about 33 GB); `COV_OUT=<dir>` sets where `work/` and `report/` go (default `$HOME/rocal_cov`).

## What runs

| Step | Script | What |
|---|---|---|
| 0 | `scripts/00_check_env.sh` | ROCm llvm tools, `ROCAL_DATA_PATH`, golden data, numpy |
| 1 | `scripts/01_build.sh <cpu\|hip>` | configure with `-DROCAL_COVERAGE_TESTS=ON` (adds the slow Jenkins-parity entries; the `coverage_extended` tests are registered whenever `ROCAL_DATA_PATH` is set), instrumented build, install into `<work>/install-<backend>` |
| 2 | `scripts/02_run_ctest.sh <backend>` | existing ctest suites in `tests/cpp_api` (incl. the Jenkins-parity entries) and `tests/pybind` |
| 3 | `scripts/03_run_coverage_extended.sh <backend>` | `tests/cpp_api/coverage_extended` sections and `tests/python_api/coverage_extended.py` |
| 3b | `scripts/03b_run_python.sh <backend>` | `tests/python_api/unit_tests.sh` matrix (slow, optional) |
| 4 | `scripts/04_report.sh <backend>` | merge profiles, `llvm-cov report` (text) and lcov export, CPU+HIP union, zero-hit functions, reachable-vs-raw (all printed, no generated documents) |

`scripts/run_all.sh [cpu|hip|both]` runs the steps in order (set `RUN_PYTHON_API=1` for step 3b).
Analysis helpers (print to stdout): `scripts/union_report.py` (CPU+HIP union), `scripts/unreachable.py` (raw vs reachable function coverage), `scripts/fn_gaps.py`
(zero-hit functions per file, demangled; `--file SUBSTR`, `--top N`).

## coverage_extended

One program, `rocal_coverage_extended <section> <device> <rocal_data root>`, built by the ctest fixture
`cov_ext_build`. Sections: `loaders`, `meta`, `aug`, `pipeline`, `errors`, `voxel` (an unknown section exits 2).
ctest names: `coverage_extended_<section>_dev<N>` (device 0, plus device 1 on a HIP build), each passing on
`rocal_coverage_extended <section>: N checks, 0 failures`. `COV_ONLY=<substring>` runs matching scenarios only.
`aug_foreign.cpp` is generated: `gen_aug_foreign.py <rocal_api_augmentation.h> > aug_foreign.cpp`.
The Python test is `coverage_extended_py_{cpu,gpu}` (`COV_PY_ONLY=<scenario substring>`).
When filtering with `ctest -R`, include `cov_ext_build`, otherwise the tests fail on a missing directory.

## Environment

| Variable | Meaning |
|---|---|
| `ROCM_PATH` | ROCm with amdclang++ and llvm tools (default `/opt/rocm`). Use the ROCm llvm: other versions give a raw-profile version mismatch |
| `ROCAL_DATA_PATH` | MIVisionX-data checkout (required) |
| `ROCAL_CIFAR10_PATH` | extracted `cifar-10-batches-bin` (optional, enables the CIFAR-10 tests) |
| `REUSE_WORK` | existing `$COV_OUT/work/<ts>`: reuse its build and install, only run tests and the report |
| `REPORT_ONLY=1` | with `REUSE_WORK`: re-merge the existing profiles and rebuild the reports |
| `SKIP_PYTHON=1` | skip pybind and python_api tests |
| `CTEST_ARGS` | replaces the ctest filter of step 2 |
| `COV_STRICT` | `1`: every `KNOWN` defect case of `coverage_extended` counts as a failure |

Typical run: `ROCM_PATH=... ROCAL_DATA_PATH=... .agent/skills/code-coverage/scripts/run_all.sh both`. Output goes to
`$HOME/rocal_cov/{work/<ts>,report}`, outside the checkout (like `$WORK` in the MIVisionX skill); set `COV_OUT=<dir>`
to put them on another disk (the build trees are tens of GB).

## Exit status
Every script exits non-zero when a configure, build, test pass, merge or report fails, but still writes the
profiles it has. A missing profile or a failing llvm tool is an error, not a silent skip.

## Known limits
- Function coverage is **not** 100%: 436 functions have zero hits in the union. `unreachable.py` excludes only
  groups that cannot run here (rocJPEG/rocDecode, hipFile, the unregistered SSD random-crop meta node).
- Library defects found by the tests (not fixed here, no library source is changed): the `known_defect` cases of
  `coverage_extended` run each one in a forked child, print a `KNOWN <id>: ...` line and stay green; a defect that
  disappears prints `FIXED <id>` (turn the case into a regular check). `COV_STRICT=1` fails on every `KNOWN` case.

  | Case id (section) | Defect |
  |---|---|
  | `box_encoder_coco` (meta) | `rocalBoxEncoder` with a COCO reader segfaults in `RingBuffer::initBoxEncoderMetaData` (`ring_buffer.cpp:206`, `_meta_data_sub_buffer_size[BUFF_DEPTH]` is indexed past the end), at `rocalVerify` |
  | `bbox_labels_without_bbox_reader`, `bbox_cords_without_bbox_reader` (meta) | `rocalGetBoundingBoxLabel` / `rocalGetBoundingBoxCords` on a pipeline that has only a label reader segfault in `RingBuffer::get_meta_read_buffers` (`ring_buffer.cpp:84`) instead of returning an empty list |
  | `video_source_missing_file` (loaders) | `rocalVideoFileSource` with a nonexistent path segfaults in `Tensor::create_from_handle` (`tensor.cpp:342`, null handle) instead of returning an error |
  | `transpose_duplicate_permutation` (aug) | `rocalTranspose` accepts a permutation with a repeated index (`{0, 0, 0}`). An out-of-range index (`{5, 1, 2}`) is rejected only after an out-of-bounds read (`vxCreateTensorFromHandle: invalid stride`) |

  The cases run on the CPU device only (a forked child is unsafe after HIP initialisation).
- GPU gates (a section skips the scenario on device 1 and prints why): ROI resize, resize-crop-mirror-fixed,
  int16 log1p, bitwise NOT, crop-and-patch, ricap, erase, resize-mirror-normalize, video loaders, checkpoint,
  serialize with loaders, `rocalToTensor` and the python `copyToExternalTensor` copy kernels. The `pipeline` section on device 1 writes its profile and exits without teardown.
- Not run: WebDataset (no libtar), `python_function` (disabled in this build), audio cases 2/10/11 in QA
  mode, torch-dependent scripts. The `unit_tests.sh` matrix has pre-existing golden failures (15 of 227).

## Lessons
- Run `ctest` with the `cov_ext_build` fixture included when filtering with `-R`.
- A HIP build is instrumented host-side only (`-Xarch_host`, `hip_no_instrument.cmake`); device kernels are not measured.
- On the GPU some scenarios fault in the library (HSA memory fault, `hipError 700`); the sections skip them on device 1 and print why
  (see the GPU gates list), and the CPU build still covers the same source files.
- Use `%p` in `LLVM_PROFILE_FILE` for processes that exit normally; the `pipeline` section on device 1 writes its profile explicitly
  with `__llvm_profile_write_file()` before `_exit()` to skip a faulting teardown.
- A stale `CMAKE_PROJECT_INCLUDE` path in a reused build tree breaks re-configure; `01_build.sh` passes the new path every time.
- Do not run `grep -r` over `work/`; it holds tens of GB.

## Outputs
Under `$COV_OUT` (default `$HOME/rocal_cov`), nothing inside the checkout: `work/<ts>/` (build trees, installs, raw profiles, logs, `coverage_report-<backend>.txt`) and
`report/` (`coverage-<backend>.{txt,lcov,profdata}`, `coverage-union.txt`, `zero-hit-functions.txt`).
No HTML or JSON is generated; the tools print and save plain text.

## Known flake
The CPU `coverage_extended_voxel_dev0` test hung once or twice under ctest (not reproducible in 12 direct runs). The 900 s ctest timeout turns it into a failure; re-run that test.
