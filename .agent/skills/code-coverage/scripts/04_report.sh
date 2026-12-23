#!/usr/bin/env bash
# Step 4: merge the profiles of one backend and run llvm-cov on them; when both backends have an lcov
# export, also print the CPU+HIP union and the raw-vs-reachable function numbers.
#   04_report.sh <cpu|hip>
# Output (outside the checkout): $COV_OUT/report/coverage-<backend>.{txt,lcov,profdata} (llvm-cov report as text),
#                       coverage-union.txt, zero-hit-functions.txt
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" "${1:-}"

[ -x "${LLVM_PROFDATA}" ] && [ -x "${LLVM_COV}" ] || { echo "ERROR: llvm tools not found under ${LLVM_BIN}" >&2; exit 1; }
[ -f "${INSTALL_PREFIX}/lib/librocal.so" ] || { echo "ERROR: no install in ${WORK}" >&2; exit 1; }

find "${WORK}"/profraw-${backend_lc}* -name '*.profraw' -type f > "${WORK}/profraw_list_${backend_lc}.txt" 2>/dev/null
n=$(wc -l < "${WORK}/profraw_list_${backend_lc}.txt")
echo "[${BACKEND}] ${n} profraw files"
[ "${n}" -gt 0 ] || { echo "ERROR: no profraw files for ${BACKEND}" >&2; exit 1; }
"${LLVM_PROFDATA}" merge -sparse --failure-mode=all -f "${WORK}/profraw_list_${backend_lc}.txt" \
  -o "${WORK}/coverage-${backend_lc}.profdata" || { echo "ERROR: llvm-profdata merge failed" >&2; exit 1; }

# Objects: the instrumented librocal.so first, the rest via -object.
COV_OBJECTS=("${INSTALL_PREFIX}/lib/librocal.so")
for so in "${INSTALL_PREFIX}"/lib/librocal_video_plugin.so "${INSTALL_PREFIX}"/lib/rocal_pybind*.so; do
  [ -f "${so}" ] && COV_OBJECTS+=(-object "${so}")
done
# Excluded: tests, system/ROCm headers, the coverage work dir and protobuf-generated sources.
COV_IGNORE="(/tests?/|conformance|/usr/|/rocm/|${COV_DIR}/work/|\\.pb\\.(cc|h)\$)"
PROF=(-instr-profile="${WORK}/coverage-${backend_lc}.profdata" -ignore-filename-regex="${COV_IGNORE}")

"${LLVM_COV}" report "${COV_OBJECTS[@]}" "${PROF[@]}" | tee "${WORK}/coverage_report-${backend_lc}.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || cov_fail "llvm-cov report failed"
"${LLVM_COV}" export "${COV_OBJECTS[@]}" "${PROF[@]}" -format=lcov > "${WORK}/coverage-${backend_lc}.lcov" || cov_fail "llvm-cov export (lcov) failed"
[ "${rc}" -eq 0 ] || exit "${rc}"
cp "${WORK}/coverage_report-${backend_lc}.txt" "${REPORT_DIR}/coverage-${backend_lc}.txt"
cp "${WORK}/coverage-${backend_lc}.profdata" "${WORK}/coverage-${backend_lc}.lcov" "${REPORT_DIR}/"

if [ -f "${REPORT_DIR}/coverage-cpu.lcov" ] && [ -f "${REPORT_DIR}/coverage-hip.lcov" ]; then
  LCOVS=(--lcov "${REPORT_DIR}/coverage-cpu.lcov" --lcov "${REPORT_DIR}/coverage-hip.lcov")
  { python3 "${SCRIPTS}/union_report.py" "${LCOVS[@]}" --zero-functions "${REPORT_DIR}/zero-hit-functions.txt" --top 15 \
      && python3 "${SCRIPTS}/unreachable.py" "${LCOVS[@]}" --zero-functions "${REPORT_DIR}/zero-hit-functions.txt"; } \
    | tee "${REPORT_DIR}/coverage-union.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || cov_fail "union / reachable computation failed"
fi
echo "Reports under ${REPORT_DIR} (work dir ${WORK})"
exit "${rc}"
