---
name: code-coverage
description: Build rocAL with LLVM source-based coverage, run the ctest suites and the coverage_extended tests on the CPU and HIP backends, and report line and function coverage (CPU+HIP union). Use when asked to measure, reproduce or raise rocAL code coverage.
---

# rocAL code coverage

Measures host-side coverage of `librocal.so`, the video plugin and `rocal_pybind` with `llvm-cov`.
rocAL picks CPU or HIP at build time (`-DBACKEND=`), so each backend is built and measured on its own and
`04_report.sh` unions the two (a line or function counts as covered if either backend hit it).
HIP device kernels are not instrumented (host pass only, `-Xarch_host`). No library source is changed by
the coverage work; everything lives under `tests/` and this skill.

## What runs

| Step | Script | What |
|---|---|---|
| 0 | `scripts/00_check_env.sh` | ROCm llvm tools, `ROCAL_DATA_PATH`, golden data, numpy |
| 1 | `scripts/01_build.sh <cpu\|hip>` | configure with `-DROCAL_COVERAGE_TESTS=ON`, instrumented build, install into `<work>/install-<backend>` |
| 2 | `scripts/02_run_ctest.sh <backend>` | existing ctest suites in `tests/cpp_api` (incl. the Jenkins-parity entries) and `tests/pybind` |
| 3 | `scripts/03_run_coverage_extended.sh <backend>` | `tests/cpp_api/coverage_extended` sections and `tests/python_api/coverage_extended_py.py` |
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
| `REUSE_WORK` | existing `work/<ts>` of the skill: reuse its build and install, only run tests and the report |
| `REPORT_ONLY=1` | with `REUSE_WORK`: re-merge the existing profiles and rebuild the reports |
| `SKIP_PYTHON=1` | skip pybind and python_api tests |
| `CTEST_ARGS` | replaces the ctest filter of step 2 |

Typical run: `ROCM_PATH=... ROCAL_DATA_PATH=... .agent/skills/code-coverage/scripts/run_all.sh both`. Output goes to
`work/<ts>` and `report/` inside the skill (both git-ignored, see `.gitignore` there); set `COV_OUT=<dir>`
to put them on another disk (the build trees are tens of GB).

## Exit status
Every script exits non-zero when a configure, build, test pass, merge or report fails, but still writes the
profiles it has. A missing profile or a failing llvm tool is an error, not a silent skip.

## Known limits (see `reports/UNCOVERED.md`)
- Function coverage is **not** 100%: 411 functions have zero hits in the union. `unreachable.py` excludes only
  groups that cannot run here (rocJPEG/rocDecode, hipFile, the unregistered SSD random-crop meta node).
- Library defects the tests avoid: `rocalBoxEncoder` crash, metadata getters without a reader, wrong-kind
  parameter updates, transpose with an invalid permutation, `exit(0)` in the video plugin on bad paths.
- GPU gates (a section skips the scenario on device 1 and prints why): ROI resize, resize-crop-mirror-fixed,
  int16 log1p, bitwise NOT, crop-and-patch, ricap, erase, resize-mirror-normalize, video loaders, checkpoint,
  serialize with loaders, `rocalToTensor` and the python `copyToExternalTensor` copy kernels. The `pipeline` section on device 1 writes its profile and exits without teardown.
- Not run: WebDataset (no libtar), `python_function` (disabled in this build), audio cases 2/10/11 in QA
  mode, torch-dependent scripts. The `unit_tests.sh` matrix has pre-existing golden failures (15 of 227).

## Reports
- `reports/rocAL_coverage_dashboard.md`: summary, per-stage table, gaps, machine-readable block.
- `reports/UNCOVERED.md`: zero-hit functions grouped by file with a reason (assigned by file-name pattern).

## Known flake
The CPU `coverage_extended_voxel_dev0` test hung once or twice under ctest (not reproducible in 12 direct runs). The 900 s ctest timeout turns it into a failure; re-run that test.
