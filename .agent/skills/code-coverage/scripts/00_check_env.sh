#!/usr/bin/env bash
# Step 0: check the tools and data the coverage run needs. Exits non-zero if something is missing.
#   00_check_env.sh [cpu|hip]
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" "${1:-cpu}"

[ -x "${LLVM_PROFDATA}" ] && [ -x "${LLVM_COV}" ] || cov_fail "llvm-profdata / llvm-cov not found under ${LLVM_BIN} (use the ROCm llvm, /opt/rocm tools give a raw-profile version mismatch)"
[ -x "${LLVM_BIN}/amdclang++" ] || cov_fail "amdclang++ not found under ${LLVM_BIN}"
[ -n "${ROCAL_DATA_PATH:-}" ] || cov_fail "ROCAL_DATA_PATH is not set (point it at a MIVisionX-data checkout)"
[ -d "${ROCAL_DATA_PATH:-/nonexistent}/rocal_data/GoldenOutputsTensor" ] || cov_fail "${ROCAL_DATA_PATH:-}/rocal_data/GoldenOutputsTensor not found"
[ -z "${EXTRA_LINKER_FLAGS}" ] && echo "WARNING: libclang_rt.csan.so / libclang_rt.profile_rocm.a not found; linking may fail with undefined __prof_rocm_* symbols" >&2
[ -n "${ROCAL_CIFAR10_PATH:-}" ] || echo "NOTE: ROCAL_CIFAR10_PATH not set, the CIFAR-10 tests are not registered" >&2
python3 -c "import numpy" 2>/dev/null || cov_fail "python3 with numpy is required"
echo "ROCM_PATH=${ROCM_PATH}  ROCAL_DATA_PATH=${ROCAL_DATA_PATH:-}  work=${WORK}  backend=${BACKEND}"
exit "${rc}"
