#!/usr/bin/env bash
# Runs the numbered steps of the code-coverage skill in order (see ../SKILL.md).
#   run_all.sh [cpu|hip|both]      (default: both)
# Env: COV_OUT (output root, default: $HOME/rocal_cov), ROCM_PATH, ROCAL_DATA_PATH (required), ROCAL_CIFAR10_PATH, REUSE_WORK, REPORT_ONLY, SKIP_PYTHON,
#      CTEST_ARGS, RUN_PYTHON_API=1 (also run the slow python_api matrix, step 3b).
# Exit status is non-zero if any step failed; profiles and reports are still written. Local only:
# nothing here commits or pushes.
set -uo pipefail
SC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_DIR="$(cd "${SC}/.." && pwd)"
COV_DIR="${COV_OUT:-${HOME}/rocal_cov}"

case "${1:-both}" in
  cpu) BACKENDS=(cpu) ;;
  hip) BACKENDS=(hip) ;;
  both) BACKENDS=(cpu hip) ;;
  *) echo "usage: $0 [cpu|hip|both]" >&2; exit 2 ;;
esac

export TS="$(date +%Y%m%d_%H%M%S)"
if [ -n "${REUSE_WORK:-}" ]; then export WORK="$(cd "${REUSE_WORK}" && pwd)"; else export WORK="${COV_DIR}/work/${TS}"; fi
mkdir -p "${WORK}"

status=0
bash "${SC}/00_check_env.sh" "${BACKENDS[0]}" || exit 1
for b in "${BACKENDS[@]}"; do
  echo "== ${b} =="
  bash "${SC}/01_build.sh" "${b}" || { status=1; continue; }
  bash "${SC}/02_run_ctest.sh" "${b}" || status=1
  bash "${SC}/03_run_coverage_extended.sh" "${b}" || status=1
  [ "${RUN_PYTHON_API:-0}" = "1" ] && { bash "${SC}/03b_run_python.sh" "${b}" || status=1; }
  bash "${SC}/04_report.sh" "${b}" || status=1
done
echo "Done. Reports under ${COV_DIR}/report, work dir ${WORK}, exit status ${status}"
exit "${status}"
