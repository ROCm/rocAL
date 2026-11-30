################################################################################
#
# MIT License
#
# Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################
cmake_minimum_required(VERSION 3.10)
# ROCM Path
if(DEFINED ENV{ROCM_PATH})
  set(ROCM_PATH $ENV{ROCM_PATH} CACHE PATH "Default ROCm installation path")
elseif(ROCM_PATH)
  message("-- INFO:ROCM_PATH Set -- ${ROCM_PATH}")
else()
  set(ROCM_PATH /opt/rocm CACHE PATH "Default ROCm installation path")
endif()
# Set AMD Clang as default compiler
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED On)
set(CMAKE_CXX_EXTENSIONS ON)
if(NOT DEFINED CMAKE_CXX_COMPILER AND EXISTS "${ROCM_PATH}/lib/llvm/bin/amdclang++")
    set(CMAKE_C_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang)
    set(CMAKE_CXX_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang++)
elseif(NOT DEFINED CMAKE_CXX_COMPILER AND NOT EXISTS "${ROCM_PATH}/lib/llvm/bin/amdclang++")
    set(CMAKE_C_COMPILER clang)
    set(CMAKE_CXX_COMPILER clang++)
endif()

project(rocal-test)

# make test with CTest
enable_testing()
include(CTest)

# The rocAL every test project builds against, passed down as ROCAL_ROOT so all of them use one
# prefix for both headers and library. From the rocAL build tree that is the install prefix: the
# test projects are configured by ctest, after `make install` has filled it, so it cannot be
# checked here. When the suite is configured on its own (e.g. from <prefix>/share/rocal/test),
# it uses the rocAL it was installed with (see cmake/RocalTestRoot.cmake), and that rocAL decides
# the backend below.
# Pass -DROCAL_ROOT=<prefix> to test a different rocAL install.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/RocalTestRoot.cmake)
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    if(NOT ROCAL_ROOT)
        set(ROCAL_ROOT ${CMAKE_INSTALL_PREFIX})
    endif()
    find_library(ROCAL_LIBRARY NAMES rocal HINTS ${ROCM_PATH}/lib)
    find_path(ROCAL_INCLUDE_DIR NAMES rocal_api.h PATHS ${ROCM_PATH}/include/rocal)
    if(ROCAL_LIBRARY AND ROCAL_INCLUDE_DIR)
        set(ROCAL_FOUND TRUE)
    endif()
else()
    rocal_test_find_rocal()
endif()

list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH}/lib/cmake)
find_package(rocdecode 1.0.0 QUIET)
find_package(rocjpeg 1.0.0 QUIET)

# When this test suite is configured standalone (e.g. the installed cpp_api tests built on
# their own), the repository top-level build does not supply ROCAL_VIDEO_TESTS_ENABLED. Default
# it ON so a working HIP/video install still runs the video tests (the previous behavior), while
# an explicit value passed down from the top-level build (ON or OFF) is still honored.
if(NOT DEFINED ROCAL_VIDEO_TESTS_ENABLED)
    option(ROCAL_VIDEO_TESTS_ENABLED "Enable the FFmpeg/rocDecode video tests" ON)
endif()

if(ROCAL_FOUND)
    message("-- ${White}${PROJECT_NAME}: Using rocAL -- \n\tLibraries:${ROCAL_LIBRARY} \n\tIncludes:${ROCAL_INCLUDE_DIR}${ColourReset}")
endif()

if(NOT ROCAL_FOUND)
    message("-- ${Yellow}${PROJECT_NAME} requires rocAL. Install rocAL before running CTests")
else()
    set(RPP_BACKEND_HIP_FOUND 0)
    if(EXISTS ${ROCM_PATH}/include/rpp/rpp_backend.h)
        file(READ ${ROCM_PATH}/include/rpp/rpp_backend.h RPP_BACKEND_FILE)
        string(REGEX MATCH "RPP_BACKEND_HIP ([0-9]*)" _ ${RPP_BACKEND_FILE})
        set(RPP_BACKEND_HIP_FOUND ${CMAKE_MATCH_1})
    endif()
    if(NOT DEFINED BACKEND AND RPP_BACKEND_HIP_FOUND)
        set(BACKEND "HIP")
    elseif(NOT DEFINED BACKEND)
        set(BACKEND "CPU")
    endif()
endif(NOT ROCAL_FOUND)

message("-- ${White}${PROJECT_NAME}: test projects use rocAL from ${ROCAL_ROOT}${ColourReset}")

message("-- ${BoldBlue}Test backend set to -- ${BACKEND}${ColourReset}")

# rocdecode_FOUND only reports that the package is present. The top-level build passes down
# whether the rocDecode decoder was actually built (core or plugin). When this suite is
# configured on its own, apply the same requirements the build uses: a HIP backend and all
# rocDecode utility sources.
if(NOT DEFINED ROCAL_VIDEO_ROCDECODE_AVAILABLE)
    set(ROCAL_VIDEO_ROCDECODE_AVAILABLE OFF)
    if(rocdecode_FOUND AND "${BACKEND}" STREQUAL "HIP")
        get_filename_component(_rocdecode_prefix_dir "${rocdecode_INCLUDE_DIR}" DIRECTORY)
        set(_rocdecode_utils_dir "${_rocdecode_prefix_dir}/share/rocdecode/utils")
        if(EXISTS "${_rocdecode_utils_dir}/rocvideodecode/roc_video_dec.cpp"
           AND EXISTS "${_rocdecode_utils_dir}/resize_kernels.cpp"
           AND EXISTS "${_rocdecode_utils_dir}/colorspace_kernels.cpp")
            set(ROCAL_VIDEO_ROCDECODE_AVAILABLE ON)
        endif()
    endif()
endif()
if(NOT "${BACKEND}" STREQUAL "HIP")
  message("-- ${Yellow}Warning: Skipping GPU tests")
endif()

# Test data comes from the same install as the rocAL under test where possible: the data next to
# this suite, then ROCAL_ROOT, then CMAKE_INSTALL_PREFIX, and ROCM_PATH last.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/images/AMD-tinyDataSet")
    set(ROCAL_TEST_DATA_PATH ${CMAKE_CURRENT_SOURCE_DIR}/data)
elseif(ROCAL_ROOT AND EXISTS "${ROCAL_ROOT}/share/rocal/test/data/images/AMD-tinyDataSet")
    set(ROCAL_TEST_DATA_PATH ${ROCAL_ROOT}/share/rocal/test/data)
elseif(CMAKE_INSTALL_PREFIX AND EXISTS "${CMAKE_INSTALL_PREFIX}/share/rocal/test/data/images/AMD-tinyDataSet")
    set(ROCAL_TEST_DATA_PATH ${CMAKE_INSTALL_PREFIX}/share/rocal/test/data)
else()
    set(ROCAL_TEST_DATA_PATH ${ROCM_PATH}/share/rocal/test/data)
endif()
set(ROCAL_TEST_IMAGES ${ROCAL_TEST_DATA_PATH}/images/AMD-tinyDataSet)
set(ROCAL_TEST_IMAGES_VAL ${ROCAL_TEST_DATA_PATH}/images/AMD-tinyDataSet-val.txt)

# 1 - basic_test_cpu
add_test(
  NAME
    basic_test_cpu
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/basic_test"
                              "${CMAKE_CURRENT_BINARY_DIR}/basic_test"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "basic_test"
            ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 1 0 224 224
)
if("${BACKEND}" STREQUAL "HIP")
  # 2 - basic_test_gpu
  add_test(NAME basic_test_gpu 
                COMMAND basic_test 
                ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 1 1 224 224
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/basic_test)
  # 3 - basic_test_gray
  add_test(NAME basic_test_gray 
                COMMAND basic_test 
                ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 1 1 224 224 0
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/basic_test)
  # 4 - basic_test_rgb
  add_test(NAME basic_test_rgb 
                COMMAND basic_test 
                ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 1 1 224 224 1
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/basic_test)
endif()

# TBD - dataloader unit test options non-functional with database - NEEDS TO BE ADDED ONCE RESOLVED
#add_test(
#  NAME
#  dataloader
#  COMMAND
#    "${CMAKE_CTEST_COMMAND}"
#            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/dataloader"
#                              "${CMAKE_CURRENT_BINARY_DIR}/dataloader"
#            --build-generator "${CMAKE_GENERATOR}"
#            --test-command "dataloader"
#            ${ROCAL_TEST_IMAGES}
#)

# 5 - dataloader_multithread_cpu
add_test(
  NAME
  dataloader_multithread_cpu
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/dataloader_multithread"
                              "${CMAKE_CURRENT_BINARY_DIR}/dataloader_multithread"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "dataloader_multithread"
            ${ROCAL_TEST_IMAGES} 0
)
if("${BACKEND}" STREQUAL "HIP")
  # 6 - dataloader_multithread_gpu
  add_test(
    NAME
    dataloader_multithread_gpu
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/dataloader_multithread"
                                "${CMAKE_CURRENT_BINARY_DIR}/dataloader_multithread_gpu"
              --build-generator "${CMAKE_GENERATOR}"
              --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
              --test-command "dataloader_multithread"
              ${ROCAL_TEST_IMAGES} 1
  )
endif()

# TBD - dataloader_tf unit test non-functional with tf dataset
#add_test(
#  NAME
#  dataloader_tf
#  COMMAND
#    "${CMAKE_CTEST_COMMAND}"
#            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/dataloader_tf"
#                              "${CMAKE_CURRENT_BINARY_DIR}/dataloader_tf"
#            --build-generator "${CMAKE_GENERATOR}"
#            --test-command "dataloader_tf"
#            ${CMAKE_CURRENT_BINARY_DIR}/data/images/AMD-tinyDataSet
#)

# performance_tests
# TBD - peformance test needs to run with default options
# 7 - performance_tests_cpu
add_test(
  NAME
    performance_tests_cpu
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/performance_tests"
                              "${CMAKE_CURRENT_BINARY_DIR}/performance_tests"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "performance_tests"
            ${ROCAL_TEST_IMAGES} 224 224 1 16 0
)
if("${BACKEND}" STREQUAL "HIP")
  # 8 - performance_tests_gpu
  add_test(NAME performance_tests_gpu 
                COMMAND performance_tests 
                ${ROCAL_TEST_IMAGES} 224 224 1 16 1
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/performance_tests)
endif()

# 9 - performance_tests_with_depth_cpu
add_test(
  NAME
  performance_tests_with_depth_cpu
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/performance_tests_with_depth"
                              "${CMAKE_CURRENT_BINARY_DIR}/performance_tests_with_depth"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "performance_tests_with_depth"
            ${ROCAL_TEST_IMAGES} 224 224 1 1 1 0
)
if("${BACKEND}" STREQUAL "HIP")
  # 10 - performance_tests_with_depth_gpu
  add_test(NAME performance_tests_with_depth_gpu 
                COMMAND performance_tests_with_depth 
                ${ROCAL_TEST_IMAGES} 224 224 1 1 1 1
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/performance_tests_with_depth)
endif()

# 11 - unit_tests_cpu
add_test(
  NAME
    unit_tests_cpu
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/unit_tests"
                              "${CMAKE_CURRENT_BINARY_DIR}/unit_tests"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "unit_tests"
            0 ${ROCAL_TEST_IMAGES} test 224 224 1 0 1
)
if("${BACKEND}" STREQUAL "HIP")
  # 12 - unit_tests_gpu
  add_test(NAME unit_tests_gpu 
                COMMAND unit_tests 
                0 ${ROCAL_TEST_IMAGES} test 224 224 1 1 1
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/unit_tests)
  # 13 - unit_tests_gray
  add_test(NAME unit_tests_gray 
                COMMAND unit_tests 
                0 ${ROCAL_TEST_IMAGES} test 224 224 1 1 0
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/unit_tests)
endif()

if("${BACKEND}" STREQUAL "HIP")
  if(ROCAL_VIDEO_TESTS_ENABLED)
    # video_tests links the librocal just built in CMAKE_LIBRARY_OUTPUT_DIRECTORY, so it also takes
    # the API headers from the same source tree instead of an installed copy.
    set(ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR "")
    if(CMAKE_LIBRARY_OUTPUT_DIRECTORY AND EXISTS "${CMAKE_SOURCE_DIR}/rocAL/include/api/rocal_api.h")
      set(ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR ${CMAKE_SOURCE_DIR}/rocAL/include/api)
    endif()
    # 14 - video_tests -- video reader with ffmpeg decoder
    add_test(
      NAME
      video_tests_ffmpeg
      COMMAND
        "${CMAKE_CTEST_COMMAND}"
                --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/video_tests"
                                  "${CMAKE_CURRENT_BINARY_DIR}/video_tests"
                --build-generator "${CMAKE_GENERATOR}"
                --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}" "-DROCAL_VIDEO_PLUGIN=${ROCAL_VIDEO_PLUGIN}" "-DROCAL_VIDEO_PLUGIN_BUILD_LIB_DIR=${CMAKE_LIBRARY_OUTPUT_DIRECTORY}" "-DROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR=${ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR}"
                --test-command "video_tests"
                ${ROCAL_TEST_DATA_PATH}/videos/AMD_driving_virtual_20.mp4
    )
    # 15 - video_tests -- video reader with rocDecode
    if(ROCAL_VIDEO_ROCDECODE_AVAILABLE)
      add_test(NAME video_tests_rocdecode
                COMMAND video_tests
                ${ROCAL_TEST_DATA_PATH}/videos/AMD_driving_virtual_20.mp4 1 1 1
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/video_tests)
    endif()
  endif()

  if(rocjpeg_FOUND)
    # 16 - basic_test_rocjpeg_gray
    add_test(NAME basic_test_rocjpeg_gray
              COMMAND basic_test 
              ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 1 1 224 224 0 1 1
              WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/basic_test)
    # 17 - basic_test_rocjpeg_rgb
    add_test(NAME basic_test_rocjpeg_rgb
              COMMAND basic_test 
              ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 1 1 224 224 1 1 1
              WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/basic_test)
  endif()
endif()

# 18 - serialization_test_cpu
add_test(
  NAME
    serialization_test_cpu
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/serialization_test"
                              "${CMAKE_CURRENT_BINARY_DIR}/serialization_test"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "serialization_test"
            ${ROCAL_TEST_IMAGES} 0
)
if("${BACKEND}" STREQUAL "HIP")
  # 19 - serialization_test_gpu
  add_test(NAME serialization_test_gpu 
                COMMAND serialization_test 
                ${ROCAL_TEST_IMAGES} 1
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/serialization_test)
endif()

# 20 - checkpoint_save
add_test(
  NAME
    checkpoint_save
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/checkpoint_test"
                              "${CMAKE_CURRENT_BINARY_DIR}/checkpoint_test"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "checkpoint_test"
            ${ROCAL_TEST_IMAGES}
            ${ROCAL_TEST_IMAGES_VAL}
            0
)

#21 - restore from checkpoint
add_test(
  NAME
    checkpoint_restore
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/checkpoint_test"
                              "${CMAKE_CURRENT_BINARY_DIR}/checkpoint_test"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command bash -c
            "./checkpoint_test ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 0 && \
             ./restore_checkpoint_test ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 0"
)

# 22 - basic_test_cpu_partial_scale
# The dataset images are 299x299 and 299 > 8 * 32, so a 32x32 decode size sends the
# TurboJPEG decoder down the tjDecompress2_partial_scale() path that basic_test_cpu's
# 224x224 never reaches. basic_test crop-resizes to 224x224 afterwards either way.
add_test(
  NAME
    basic_test_cpu_partial_scale
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/basic_test"
                              "${CMAKE_CURRENT_BINARY_DIR}/basic_test"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "basic_test"
            ${ROCAL_TEST_IMAGES} ${ROCAL_TEST_IMAGES_VAL} 1 0 32 32
)
# A failed decode leaves a blank image and the pipeline carries on, so basic_test exits 0
# either way. The decoder's complaint on stderr is the only signal, hence the regex.
set_tests_properties(basic_test_cpu_partial_scale PROPERTIES
    FAIL_REGULAR_EXPRESSION "Buffer passed to JPEG library is too small;\\[ERR\\]")

# 23 - unit_tests_one_hot
# unit_tests fails the run when the one hot row of a sample names a different class than its
# integer label. The dataset is one flat folder, so the folder label reader labels every sample
# 0 and the expected row is 1 0; an encoder that reserves the last column for label 0 writes
# 0 1 instead and the test catches it.
add_test(
  NAME
    unit_tests_one_hot
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/unit_tests"
                              "${CMAKE_CURRENT_BINARY_DIR}/unit_tests_one_hot"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_ROOT=${ROCAL_ROOT}"
            --test-command "unit_tests"
            0 ${ROCAL_TEST_IMAGES} one_hot 224 224 0 0 1 2
)

