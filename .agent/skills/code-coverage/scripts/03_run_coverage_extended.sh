#!/usr/bin/env bash
# Step 3: the coverage_extended tests (they reach code the other suites do not):
#   * tests/cpp_api/coverage_extended   sections loaders meta aug pipeline errors voxel
#                                       (ctest coverage_extended_<section>_dev<N>, device 1 only for HIP)
#   * tests/python_api/coverage_extended_py.py   (ctest coverage_extended_py_{cpu,gpu})
#   03_run_coverage_extended.sh <cpu|hip>
# Run one section by hand:  COV_ONLY=<scenario substring> rocal_coverage_extended <section> <dev> <data>
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" "${1:-}"
[ "${REPORT_ONLY:-0}" = "1" ] && exit 0
[ -f "${INSTALL_PREFIX}/lib/librocal.so" ] || { echo "ERROR: no install in ${WORK}, run 01_build.sh first" >&2; exit 1; }
mkdir -p "${PROFRAW_DIR}"

echo "[${BACKEND}] coverage_extended (C++ sections)"
export LLVM_PROFILE_FILE="${PROFRAW_DIR}/api_%p.profraw"
( cd "${BUILD_DIR}" && ctest --output-on-failure -R "cov_ext_build|coverage_extended_" 2>&1 \
    | tee "${WORK}/ctest-coverage_extended-${backend_lc}-${TS}.log"; exit "${PIPESTATUS[0]}" ) || cov_fail "coverage_extended C++ sections failed"

if [ "${SKIP_PYTHON:-0}" != "1" ]; then
  echo "[${BACKEND}] coverage_extended (python)"
  mkdir -p "${PYBIND_BUILD}"
  PY_NO_GPU=()
  [ "${BACKEND}" = "CPU" ] && PY_NO_GPU=(-DROCAL_COVERAGE_NO_GPU=ON)
  cmake -S "${ROOT}/tests/pybind" -B "${PYBIND_BUILD}" -DROCM_PATH="${INSTALL_PREFIX}" -DROCAL_COVERAGE_TESTS=ON \
    "${PY_NO_GPU[@]}" > "${WORK}/configure-pybind-${backend_lc}.log" 2>&1 || cov_fail "pybind configure failed"
  export LLVM_PROFILE_FILE="${PROFRAW_DIR}/pybind_ext_%p.profraw"
  export LD_PRELOAD="${INSTALL_PREFIX}/lib/librocal.so"
  ( cd "${PYBIND_BUILD}" && ctest --output-on-failure -R coverage_extended_py 2>&1 \
      | tee "${WORK}/ctest-coverage_extended_py-${backend_lc}-${TS}.log"; exit "${PIPESTATUS[0]}" ) || cov_fail "coverage_extended python test failed"
  unset LD_PRELOAD
fi
exit "${rc}"
