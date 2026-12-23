#!/usr/bin/env bash
# Step 2: the regular ctest suites (tests/cpp_api incl. the Jenkins-parity entries, tests/pybind).
#   02_run_ctest.sh <cpu|hip>
# The coverage_extended tests are left to 03_run_coverage_extended.sh. CTEST_ARGS replaces the filter.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" "${1:-}"
[ "${REPORT_ONLY:-0}" = "1" ] && exit 0
[ -f "${INSTALL_PREFIX}/lib/librocal.so" ] || { echo "ERROR: no install in ${WORK}, run 01_build.sh first" >&2; exit 1; }
mkdir -p "${PROFRAW_DIR}"

echo "[${BACKEND}] tests/cpp_api (ctest)"
export LLVM_PROFILE_FILE="${PROFRAW_DIR}/cpp_api_%p.profraw"
# shellcheck disable=SC2086
( cd "${BUILD_DIR}" && ctest --output-on-failure ${CTEST_ARGS:--E "coverage_extended_|cov_ext_build"} 2>&1 \
    | tee "${WORK}/ctest-cpp_api-${backend_lc}-${TS}.log"; exit "${PIPESTATUS[0]}" ) || cov_fail "cpp_api ctest failed"

if [ "${SKIP_PYTHON:-0}" != "1" ]; then
  echo "[${BACKEND}] tests/pybind (ctest)"
  mkdir -p "${PYBIND_BUILD}"
  PY_NO_GPU=()
  [ "${BACKEND}" = "CPU" ] && PY_NO_GPU=(-DROCAL_COVERAGE_NO_GPU=ON)
  cmake -S "${ROOT}/tests/pybind" -B "${PYBIND_BUILD}" -DROCM_PATH="${INSTALL_PREFIX}" -DROCAL_COVERAGE_TESTS=ON \
    "${PY_NO_GPU[@]}" 2>&1 | tee "${WORK}/configure-pybind-${backend_lc}.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || cov_fail "pybind configure failed"
  export LLVM_PROFILE_FILE="${PROFRAW_DIR}/pybind_%p.profraw"
  # librocal.so built with instrumentation has a large static TLS block; python's late dlopen() of it
  # fails ("cannot allocate memory in static TLS block") unless the library is preloaded.
  export LD_PRELOAD="${INSTALL_PREFIX}/lib/librocal.so"
  ( cd "${PYBIND_BUILD}" && ctest --output-on-failure -E coverage_extended_py 2>&1 \
      | tee "${WORK}/ctest-pybind-${backend_lc}-${TS}.log"; exit "${PIPESTATUS[0]}" ) || cov_fail "pybind ctest failed"
  unset LD_PRELOAD
fi
exit "${rc}"
