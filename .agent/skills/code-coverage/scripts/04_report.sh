#!/usr/bin/env bash
# Step 4: merge the profiles of one backend, write the llvm-cov reports, and (when both backends have a
# report) the CPU+HIP union plus the zero-hit function list and the reachable-vs-raw numbers.
#   04_report.sh <cpu|hip>
# Output (git-ignored): <skill>/report/coverage-<backend>.{md,lcov,profdata}, coverage-union.md,
#                       zero-hit-functions.txt, reachable.md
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
COV_IGNORE='(/tests?/|conformance|/usr/|/rocm/|/code-coverage/work/|\.pb\.(cc|h)$)'
PROF=(-instr-profile="${WORK}/coverage-${backend_lc}.profdata" -ignore-filename-regex="${COV_IGNORE}")

"${LLVM_COV}" report "${COV_OBJECTS[@]}" "${PROF[@]}" | tee "${WORK}/coverage_report-${backend_lc}.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || cov_fail "llvm-cov report failed"
"${LLVM_COV}" export "${COV_OBJECTS[@]}" "${PROF[@]}" -format=text > "${WORK}/coverage-${backend_lc}.json" || cov_fail "llvm-cov export (json) failed"
"${LLVM_COV}" export "${COV_OBJECTS[@]}" "${PROF[@]}" -format=lcov > "${WORK}/coverage-${backend_lc}.lcov" || cov_fail "llvm-cov export (lcov) failed"
[ "${rc}" -eq 0 ] || exit "${rc}"

python3 "${SCRIPTS}/generate_report.py" --json "${WORK}/coverage-${backend_lc}.json" \
  --title "rocAL Code Coverage Report (${BACKEND})" --strip-prefix "rocAL/" \
  --out "${REPORT_DIR}/coverage-${backend_lc}.md" || cov_fail "summary generation failed"
cp "${WORK}/coverage-${backend_lc}.profdata" "${WORK}/coverage-${backend_lc}.lcov" "${REPORT_DIR}/"

if [ -f "${REPORT_DIR}/coverage-cpu.lcov" ] && [ -f "${REPORT_DIR}/coverage-hip.lcov" ]; then
  python3 "${SCRIPTS}/union_report.py" --lcov "${REPORT_DIR}/coverage-cpu.lcov" --lcov "${REPORT_DIR}/coverage-hip.lcov" \
    --out "${REPORT_DIR}/coverage-union.md" --zero-functions "${REPORT_DIR}/zero-hit-functions.txt" || cov_fail "union report failed"
  python3 "${SCRIPTS}/unreachable.py" --zero-functions "${REPORT_DIR}/zero-hit-functions.txt" \
    --union "${REPORT_DIR}/coverage-union.md" --out "${REPORT_DIR}/reachable.md" || cov_fail "reachable report failed"
fi
echo "Reports under ${REPORT_DIR} (work dir ${WORK})"
exit "${rc}"
