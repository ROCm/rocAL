#!/usr/bin/env bash
# Shared settings for the rocAL code-coverage scripts. Source it, do not run it:
#   source "$(dirname "${BASH_SOURCE[0]}")/env.sh" <cpu|hip>
#
# rocAL selects CPU or HIP at BUILD time (-DBACKEND=), so each backend is built, tested and measured
# on its own; 04_report.sh unions the two. Nothing here runs sudo, commits or pushes.
#
# Inputs (environment):
#   ROCM_PATH           ROCm with amdclang++, llvm-profdata, llvm-cov (default /opt/rocm)
#   ROCAL_DATA_PATH     MIVisionX-data checkout (required)
#   ROCAL_CIFAR10_PATH  extracted cifar-10-batches-bin dir (optional, enables the CIFAR-10 tests)
#   REUSE_WORK          existing $COV_OUT/work/<ts> dir: reuse its build/install, only run tests + report
#   REPORT_ONLY         1: with REUSE_WORK, only re-merge the existing profiles and rebuild the reports
#   SKIP_PYTHON         1: skip the pybind ctest and the python_api unit tests
#   CTEST_ARGS          replaces the default ctest filter of 02_run_ctest.sh
#   COV_OUT             output root holding work/ and report/ (default: $HOME/rocal_cov, outside the checkout)
#   HIP_COVERAGE_FLAGS  override the HIP instrumentation flags (default: host side only via -Xarch_host)

COV_BACKEND_ARG="${1:-${COV_BACKEND_ARG:-}}"
case "${COV_BACKEND_ARG}" in
  cpu) BACKEND=CPU ;;
  hip) BACKEND=HIP ;;
  *) echo "ERROR: backend argument must be cpu or hip (got '${COV_BACKEND_ARG}')" >&2; return 2 2>/dev/null || exit 2 ;;
esac
backend_lc="${COV_BACKEND_ARG}"

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="${SKILL_DIR}/scripts"
ROOT="$(cd "${SKILL_DIR}/../../.." && pwd)"          # repository root
# Everything generated lives outside the checkout, under $COV_OUT (default $HOME/rocal_cov):
# work/<ts> (build trees, installs, raw profiles, logs: tens of GB) and report/ (llvm-cov reports).
# Point COV_OUT at a disk with room for the build trees.
COV_DIR="${COV_OUT:-${HOME}/rocal_cov}"
REPORT_DIR="${COV_DIR}/report"
mkdir -p "${COV_DIR}/work" "${REPORT_DIR}"

: "${ROCM_PATH:=/opt/rocm}"
export ROCM_PATH
LLVM_BIN="${ROCM_PATH}/lib/llvm/bin"
LLVM_PROFDATA="${LLVM_BIN}/llvm-profdata"
LLVM_COV="${LLVM_BIN}/llvm-cov"

# Work directory: REUSE_WORK, else the one exported by the caller (WORK), else the newest one
# (01_build.sh creates a fresh one when none of these apply).
if [ -n "${REUSE_WORK:-}" ]; then
  WORK="$(cd "${REUSE_WORK}" && pwd)"
elif [ -z "${WORK:-}" ] && [ -f "${COV_DIR}/work/.latest" ] && [ "${COV_NEW_WORK:-0}" != "1" ]; then
  WORK="$(cat "${COV_DIR}/work/.latest")"
fi
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
if [ -z "${WORK:-}" ]; then
  WORK="${COV_DIR}/work/${TS}"
fi
mkdir -p "${WORK}"
echo "${WORK}" > "${COV_DIR}/work/.latest"
export WORK TS

BUILD_DIR="${WORK}/build-${backend_lc}"
INSTALL_PREFIX="${WORK}/install-${backend_lc}"
PYBIND_BUILD="${WORK}/pybind-${backend_lc}"
# every profile directory of one backend is merged by 04_report.sh (same build => same counter layout)
PROFRAW_DIR="${WORK}/profraw-${backend_lc}-${TS}"
if [ "${REPORT_ONLY:-0}" = "1" ]; then
  PROFRAW_DIR="$(ls -1dt "${WORK}"/profraw-${backend_lc}-* 2>/dev/null | head -1)"
fi

# amdclang++/lld auto-link the generic libclang_rt.profile.a once any target is instrumented, which
# leaves __prof_rocm::* and __sanitizer_internal_mem* undefined; profile_rocm.a + csan.so resolve them.
EXTRA_LINKER_FLAGS=""
if [ -x "${LLVM_BIN}/amdclang++" ]; then
  CRT_LIBDIR="$("${LLVM_BIN}/amdclang++" -print-resource-dir)/lib/x86_64-unknown-linux-gnu"
  if [ -f "${CRT_LIBDIR}/libclang_rt.csan.so" ] && [ -f "${CRT_LIBDIR}/libclang_rt.profile_rocm.a" ]; then
    EXTRA_LINKER_FLAGS="-L${CRT_LIBDIR} -Wl,-rpath,${CRT_LIBDIR} -lclang_rt.csan ${CRT_LIBDIR}/libclang_rt.profile_rocm.a"
  fi
fi

# Test-side environment shared by the run steps.
export LD_LIBRARY_PATH="${INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${INSTALL_PREFIX}/lib:${PYTHONPATH:-}"

# Prefix the failures of a step: every script ends with `exit "${rc}"`, so a failing test or report
# makes the whole run non-zero, but the profiles that were produced are still written.
cov_fail() { echo "FAIL: $*" >&2; rc=1; }
rc=0
