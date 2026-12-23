#!/usr/bin/env bash
# Step 1: configure, build and install rocAL with LLVM source-based coverage instrumentation.
#   01_build.sh <cpu|hip>
# Installs into <work>/install-<backend> (no sudo). With REUSE_WORK and an existing install this
# only re-runs cmake so that new ctest registrations are picked up.
set -uo pipefail
[ -z "${REUSE_WORK:-}" ] && export COV_NEW_WORK="${COV_NEW_WORK:-1}"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" "${1:-}"

if [ -n "${REUSE_WORK:-}" ] && [ -f "${INSTALL_PREFIX}/lib/librocal.so" ]; then
  echo "[${BACKEND}] Reusing build and install in ${WORK}"
  if [ "${REPORT_ONLY:-0}" != "1" ]; then
    RECONF=(-DROCAL_COVERAGE_TESTS=ON)
    # the project-include path is cached: refresh it in case the build tree predates the scripts location
    [ "${BACKEND}" = "HIP" ] && RECONF+=(-DCMAKE_PROJECT_INCLUDE="${SCRIPTS}/hip_no_instrument.cmake")
    cmake -S "${ROOT}" -B "${BUILD_DIR}" "${RECONF[@]}" > "${WORK}/reconfigure-${backend_lc}.log" 2>&1 \
      || cov_fail "re-configure failed, see ${WORK}/reconfigure-${backend_lc}.log"
  fi
  exit "${rc}"
fi

mkdir -p "${BUILD_DIR}"
# rocAL's find_package(pybind11 CONFIG) has no hints of its own: point it at the pip package.
PYBIND11_DIR_ARGS=()
if python3 -m pybind11 --cmakedir >/dev/null 2>&1; then
  PYBIND11_DIR_ARGS=(-Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)")
fi
# HIP: instrument the host pass only (-Xarch_host); the device compile pass must stay plain.
CXX_FLAGS="-fprofile-instr-generate -fcoverage-mapping"
HIP_PROJECT_INCLUDE=()
if [ "${BACKEND}" = "HIP" ]; then
  CXX_FLAGS="${HIP_COVERAGE_FLAGS:--Xarch_host -fprofile-instr-generate -Xarch_host -fcoverage-mapping}"
  HIP_PROJECT_INCLUDE=(-DCMAKE_PROJECT_INCLUDE="${SCRIPTS}/hip_no_instrument.cmake")
fi

echo "[${BACKEND}] Configure"
# LibTar only gates the optional WebDataset reader and apt's libtar.a is not -fPIC, so it is skipped.
cmake -S "${ROOT}" -B "${BUILD_DIR}" \
  "${HIP_PROJECT_INCLUDE[@]}" \
  -DROCM_PATH="${ROCM_PATH}" -DBACKEND="${BACKEND}" -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="${CXX_FLAGS}" \
  -DCMAKE_SHARED_LINKER_FLAGS="${EXTRA_LINKER_FLAGS}" -DCMAKE_EXE_LINKER_FLAGS="${EXTRA_LINKER_FLAGS}" \
  -DBUILD_PYPACKAGE=ON -DROCAL_COVERAGE_TESTS=ON \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
  "${PYBIND11_DIR_ARGS[@]}" -DCMAKE_DISABLE_FIND_PACKAGE_LibTar=ON \
  2>&1 | tee "${WORK}/configure-${backend_lc}.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { cov_fail "configure failed"; exit "${rc}"; }

echo "[${BACKEND}] Build"
cmake --build "${BUILD_DIR}" -j"$(nproc)" 2>&1 | tee "${WORK}/build-${backend_lc}.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { cov_fail "build failed"; exit "${rc}"; }

echo "[${BACKEND}] Install -> ${INSTALL_PREFIX}"
cmake --install "${BUILD_DIR}" 2>&1 | tee "${WORK}/install-${backend_lc}.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || cov_fail "install failed"
[ -f "${INSTALL_PREFIX}/lib/librocal.so" ] || cov_fail "${INSTALL_PREFIX}/lib/librocal.so not found"
exit "${rc}"
