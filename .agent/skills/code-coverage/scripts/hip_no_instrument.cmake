# Passed as -DCMAKE_PROJECT_INCLUDE=... for HIP-backend coverage builds.
#
# The HIP translation units (the kernel launchers in rocAL_hip/ and the rocDecode kernel sources
# the video plugin compiles) are compiled for host AND device by the same amdclang++ invocation.
# With host instrumentation on, clang emits an `__llvm_profile_sections_<id>` shadow variable
# for them, which the HIP runtime then cannot find in the (non-instrumented) device code object:
#   "Cannot create GlobalVar Obj for symbol: __llvm_profile_sections_..." -> abort at exit.
# So these few files are left un-instrumented; everything else keeps full coverage.
set(_cov_hip_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/rocal_hip_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/box_encoder_hip.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/hip_kernels.cpp)
if(DEFINED ROCM_PATH)
  list(APPEND _cov_hip_srcs
      ${ROCM_PATH}/share/rocdecode/utils/resize_kernels.cpp
      ${ROCM_PATH}/share/rocdecode/utils/colorspace_kernels.cpp)
endif()
foreach(_f ${_cov_hip_srcs})
  set_source_files_properties(${_f} PROPERTIES
      COMPILE_OPTIONS "-fno-profile-instr-generate;-fno-coverage-mapping")
endforeach()
