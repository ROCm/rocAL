#!/usr/bin/env bash
# Step 3b: the Jenkins python_api matrix (tests/python_api/unit_tests.sh). Slow (tens of minutes).
# Known: 15 of the 227 golden-output comparisons fail independently of coverage, so a non-zero exit
# of unit_tests.sh is reported as a warning, not as a failure of the coverage run.
#   03b_run_python.sh <cpu|hip>
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" "${1:-}"
[ "${REPORT_ONLY:-0}" = "1" ] && exit 0
[ "${SKIP_PYTHON:-0}" = "1" ] && exit 0
[ -f "${INSTALL_PREFIX}/lib/librocal.so" ] || { echo "ERROR: no install in ${WORK}, run 01_build.sh first" >&2; exit 1; }
mkdir -p "${PROFRAW_DIR}"
DEV_ARG=0
[ "${BACKEND}" = "HIP" ] && DEV_ARG=1
export LLVM_PROFILE_FILE="${PROFRAW_DIR}/python_api_%p.profraw"
export LD_PRELOAD="${INSTALL_PREFIX}/lib/librocal.so"
( cd "${ROOT}/tests/python_api" && bash unit_tests.sh "${DEV_ARG}" 2>&1 | tee "${WORK}/python_api-${backend_lc}-${TS}.log"; exit "${PIPESTATUS[0]}" ) \
  || echo "WARNING: python_api unit_tests.sh reported failures (see ${WORK}/python_api-${backend_lc}-${TS}.log)" >&2
unset LD_PRELOAD
find "${ROOT}/tests/python_api" -maxdepth 1 \( -name 'rocal_python_unittest_output_folder_*' -o -name 'rocal_unittest_log_file_*' \) \
  -exec mv {} "${WORK}/" \; 2>/dev/null || true
exit "${rc}"
