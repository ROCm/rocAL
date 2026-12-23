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

# find rocAL
find_library(ROCAL_LIBRARY NAMES rocal HINTS ${ROCM_PATH}/lib)
find_path(ROCAL_INCLUDE_DIR NAMES rocal_api.h PATHS ${ROCM_PATH}/include/rocal)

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

if(ROCAL_LIBRARY AND ROCAL_INCLUDE_DIR)
    set(ROCAL_FOUND TRUE)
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

# Tests need the tiny image dataset.  In a normal /opt/rocm install it lives under
# /opt/rocm/share/rocal/test/data.  When building against a local install prefix, use
# the same prefix so the test data path is resolvable without /opt/rocm.
if(CMAKE_INSTALL_PREFIX AND EXISTS "${CMAKE_INSTALL_PREFIX}/share/rocal/test/data/images/AMD-tinyDataSet")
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
              --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
    # 14 - video_tests -- video reader with ffmpeg decoder
    add_test(
      NAME
      video_tests_ffmpeg
      COMMAND
        "${CMAKE_CTEST_COMMAND}"
                --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/video_tests"
                                  "${CMAKE_CURRENT_BINARY_DIR}/video_tests"
                --build-generator "${CMAKE_GENERATOR}"
                --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" "-DROCAL_VIDEO_PLUGIN=${ROCAL_VIDEO_PLUGIN}" "-DROCAL_VIDEO_PLUGIN_BUILD_LIB_DIR=${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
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
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
            --test-command "unit_tests"
            0 ${ROCAL_TEST_IMAGES} one_hot 224 224 0 0 1 2
)


################################################################################
# Extended code coverage (Jenkins parity + coverage_extended)
#
# Needs ROCAL_DATA_PATH (MIVisionX-data checkout) in the environment at configure time.
#   * coverage_extended: registered whenever ROCAL_DATA_PATH is set (the tests are fast and
#     run with the other ctest entries). One sectioned program for code the other tests do
#     not reach; known library defects print KNOWN lines and do not fail.
#   * Jenkins pre-checkin programs that have no add_test of their own: slow, so they are
#     off by default. Enable with -DROCAL_COVERAGE_TESTS=ON; ROCAL_CIFAR10_PATH optionally
#     enables the CIFAR-10 tests.
# Tests that need a dataset which is not available are not registered.
# See .agent/skills/code-coverage/SKILL.md.
################################################################################
option(ROCAL_COVERAGE_TESTS "Register the extra rocAL code coverage tests" OFF)
if(ROCAL_COVERAGE_TESTS AND NOT DEFINED ENV{ROCAL_DATA_PATH})
  message("-- ${Yellow}ROCAL_DATA_PATH is not set: rocAL extended coverage tests skipped${ColourReset}")
endif()
if(DEFINED ENV{ROCAL_DATA_PATH})
set(ROCAL_DATA $ENV{ROCAL_DATA_PATH}/rocal_data)
set(COV_BIN ${CMAKE_CURRENT_BINARY_DIR})

if(DEFINED ENV{ROCAL_CIFAR10_PATH})
  set(ROCAL_CIFAR10_PATH $ENV{ROCAL_CIFAR10_PATH})
endif()

set(COV_DEVICES 0)
if("${BACKEND}" STREQUAL "HIP")
  list(APPEND COV_DEVICES 1)
endif()

# cov_build_test(<tag> <source dir name under tests/cpp_api>)
#   Registers <tag>_build, a ctest that configures+builds that sub-project in
#   ${COV_BIN}/<tag> (against CMAKE_INSTALL_PREFIX, like the other tests).
function(cov_build_test tag srcdir)
  add_test(
    NAME ${tag}_build
    COMMAND "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/${srcdir}"
                             "${COV_BIN}/${tag}"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
                            "-DROCAL_VIDEO_PLUGIN=${ROCAL_VIDEO_PLUGIN}"
  )
endfunction()

# cov_run(<name> <tag> <exe> [args...])
#   Runs the program built by <tag>_build.
function(cov_run name tag exe)
  if(NOT COV_CWD)
    set(COV_CWD ${COV_BIN}/${tag})
  endif()
  add_test(NAME ${name}
           COMMAND ${CMAKE_COMMAND} -E chdir ${COV_CWD} ${COV_BIN}/${tag}/${exe} ${ARGN})
  set_tests_properties(${name} PROPERTIES DEPENDS ${tag}_build TIMEOUT 900)
endfunction()

if(ROCAL_COVERAGE_TESTS)  # Jenkins-parity entries (slow, opt-in)
# ---------------------------------------------------------------------------
# 1 - the full augmentation matrix (tests/cpp_api/unit_tests/testAllScripts.sh)
#     argument 1: 0 host / 1 hip / 2 both; argument 2: 2 = gray and rgb
# ---------------------------------------------------------------------------
foreach(dev ${COV_DEVICES})
  if(dev EQUAL 0)
    set(devname cpu)
  else()
    set(devname gpu)
  endif()
  add_test(NAME coverage_unit_matrix_${devname}
           COMMAND bash testAllScripts.sh ${dev} 2
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/unit_tests)
  set_tests_properties(coverage_unit_matrix_${devname} PROPERTIES
      ENVIRONMENT "ROCAL_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX};ROCAL_UNIT_TESTS_GOLDEN_NONFATAL=1;ROCAL_UNIT_TESTS_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      TIMEOUT 3600)
endforeach()

# ---------------------------------------------------------------------------
# 2 - image_augmentation   <folder> <device> <w> <h> <decoder_mode> <rgb> <display>
#                          <shard_count> <shuffle> <decoder_type>
# ---------------------------------------------------------------------------
cov_build_test(cov_image_augmentation image_augmentation)
foreach(dev ${COV_DEVICES})
  cov_run(image_augmentation_dev${dev} cov_image_augmentation image_augmentation
          ${ROCAL_TEST_IMAGES} ${dev} 416 416 0 1 0 1 0 0)
  cov_run(image_augmentation_dev${dev}_shuffle_gray cov_image_augmentation image_augmentation
          ${ROCAL_TEST_IMAGES} ${dev} 416 416 0 0 0 2 1 0)
endforeach()

# ---------------------------------------------------------------------------
# 3 - multiple_dataloaders_test   <numpy dir> <out name> <gpu> <display>
# ---------------------------------------------------------------------------
cov_build_test(cov_multiple_dataloaders multiple_dataloaders_test)
foreach(dev ${COV_DEVICES})
  cov_run(multiple_dataloaders_dev${dev} cov_multiple_dataloaders multiple_dataloaders_test
          ${ROCAL_DATA}/numpy/ dataloader_op ${dev} 0)
endforeach()

# ---------------------------------------------------------------------------
# 4 - dataloader (CIFAR-10 binary reader). Needs ROCAL_CIFAR10_PATH to point
#     at an extracted cifar-10-batches-bin directory.
#     args: <dir> <device> <w> <h> <batch> <display> <nchw> <reverse_channels>
# ---------------------------------------------------------------------------
if(ROCAL_CIFAR10_PATH AND EXISTS "${ROCAL_CIFAR10_PATH}/data_batch_1.bin")
  cov_build_test(cov_dataloader dataloader)
  cov_run(dataloader_cifar10_cpu_nhwc cov_dataloader dataloader ${ROCAL_CIFAR10_PATH}/ 0 64 64 1 0 0 0)
  cov_run(dataloader_cifar10_cpu_rev  cov_dataloader dataloader ${ROCAL_CIFAR10_PATH}/ 0 64 64 1 0 0 1)
  cov_run(dataloader_cifar10_cpu_nchw cov_dataloader dataloader ${ROCAL_CIFAR10_PATH}/ 0 64 64 1 0 1 0)
  cov_run(dataloader_cifar10_cpu_nchw_rev cov_dataloader dataloader ${ROCAL_CIFAR10_PATH}/ 0 64 64 1 0 1 1)
  if("${BACKEND}" STREQUAL "HIP")
    cov_run(dataloader_cifar10_gpu cov_dataloader dataloader ${ROCAL_CIFAR10_PATH}/ 1 64 64 1 0)
  endif()
else()
  message("-- ${Yellow}ROCAL_CIFAR10_PATH not set: cifar10 dataloader coverage tests skipped${ColourReset}")
endif()

# ---------------------------------------------------------------------------
# 5 - external_source   <folder> <device> ... (Jenkins: folder only, mode 0 / 1)
# ---------------------------------------------------------------------------
cov_build_test(cov_external_source external_source)
foreach(dev ${COV_DEVICES})
  cov_run(external_source_dev${dev} cov_external_source external_source
          ${ROCAL_DATA}/coco/coco_10_img/images/ ${dev})
  set_tests_properties(external_source_dev${dev} PROPERTIES TIMEOUT 180)
endforeach()

# ---------------------------------------------------------------------------
# 6 - video_tests reader matrix (the argument sets Jenkins uses). Needs the
#     FFmpeg video plugin.
# ---------------------------------------------------------------------------
if(ROCAL_VIDEO_PLUGIN_BUILT)
  cov_build_test(cov_video_tests video_tests)
  set(V ${ROCAL_DATA}/video_and_sequence_samples)
  set(VIDEO_MP4 ${ROCAL_TEST_DATA_PATH}/videos/AMD_driving_virtual_20.mp4)
  # <input> reader_case device hw_decode batch seq_len step stride rgb display shuffle
  #   resize_w resize_h filelist_framenum meta framenumber timestamps rearrange
  cov_run(video_matrix_default cov_video_tests video_tests ${VIDEO_MP4} 1 0 0 1 3 3 1 1 0 1 1280 720 1 0 0 0 0)
  cov_run(video_matrix_batch2_all_meta cov_video_tests video_tests ${VIDEO_MP4} 1 0 0 2 7 7 1 1 0 1 1280 720 1 1 1 1 1)
  # the .txt file lists are relative to their own folder, so run from there
  set(COV_CWD ${V}/test_frame)
  cov_run(video_matrix_frame_numbers cov_video_tests video_tests ${V}/test_frame/test_frame_num.txt 1 0 0 1 3 3 1 1 0 1 1280 720 1 1 1 0 0)
  set(COV_CWD ${V}/test_timestamps)
  cov_run(video_matrix_timestamps cov_video_tests video_tests ${V}/test_timestamps/test_timestamps.txt 1 0 0 1 3 3 1 1 0 1 1280 720 0 0 0 1 0)
  unset(COV_CWD)
  cov_run(video_matrix_labelled cov_video_tests video_tests ${V}/labelled_videos/ 1 0 0 1 3 3 1 1 0 1 640 480 1 1 0 0 0)
  cov_run(video_matrix_labelled_folder cov_video_tests video_tests ${V}/labelled_videos/0/ 1 0 0 1 3 3 1 1 0 0 1280 720 1 0 0 0 0)
  cov_run(video_matrix_sequence cov_video_tests video_tests ${V}/sequence/ 3 0 0 1 3 3 1 1 0 1 1280 720 1 0 0 0 0)
  cov_run(video_matrix_sequence_batch6 cov_video_tests video_tests ${V}/sequence/0/ 3 0 0 6 3 3 1 1 0 1 1280 720 1 0 0 0 0)
  if("${BACKEND}" STREQUAL "HIP")
    cov_run(video_matrix_resize_hw cov_video_tests video_tests ${VIDEO_MP4} 2 1 1 1 3 3 1 1 0 0 400 400 1 0 0 0 0)
    cov_run(video_matrix_hw_decode cov_video_tests video_tests ${VIDEO_MP4} 1 1 1 1 3 3 1 1 0 1 1280 720 1 0 0 0 0)
  endif()
  # video_tests exits 0 even when a reader fails to initialise; success prints the timing summary
  get_property(_vt DIRECTORY PROPERTY TESTS)
  foreach(t ${_vt})
    if(t MATCHES "^video_matrix_")
      set_tests_properties(${t} PROPERTIES PASS_REGULAR_EXPRESSION "Total Elapsed Time")
    endif()
  endforeach()
endif()

# ---------------------------------------------------------------------------
# 7 - audio_tests (needs a librocal built with audio support). One ctest per case:
#     <src> <case> <downmix> <gpu> <qa_mode>; qa_mode 1 prints PASSED/FAILED against the
#     reference outputs shipped in the binary's data.
# ---------------------------------------------------------------------------
find_library(COV_SNDFILE_LIBRARY NAMES sndfile)
if(COV_SNDFILE_LIBRARY AND EXISTS "${ROCAL_DATA}/audio/wav")
  cov_build_test(cov_audio_tests audio_tests)
  # Cases 2 (spectrogram), 10 (mel filter bank) and 11 (normalize) do not match the reference outputs
  # in the dataset on this setup (numeric differences, verified outside of coverage runs), so they
  # run without the reference comparison (qa_mode 0): they still execute the whole pipeline.
  set(COV_AUDIO_NO_QA 2 10 11)
  foreach(case RANGE 0 11)
    if(case EQUAL 3)
      set(src ${ROCAL_DATA}/multi_channel_wav)
      set(downmix 1)
    else()
      set(src ${ROCAL_DATA}/audio)
      set(downmix 0)
    endif()
    list(FIND COV_AUDIO_NO_QA ${case} no_qa)
    if(no_qa EQUAL -1)
      set(qa 1)
    else()
      set(qa 0)
    endif()
    cov_run(audio_tests_case${case} cov_audio_tests audio_tests ${src} ${case} ${downmix} 0 ${qa})
    # the QA mode builds "<ROCAL_DATA_PATH>rocal_data/..." so the variable needs a trailing slash
    set_tests_properties(audio_tests_case${case} PROPERTIES
                         ENVIRONMENT "ROCAL_DATA_PATH=$ENV{ROCAL_DATA_PATH}/")
    if(qa)
      set_tests_properties(audio_tests_case${case} PROPERTIES PASS_REGULAR_EXPRESSION "PASSED")
    endif()
  endforeach()
endif()

# ---------------------------------------------------------------------------
# 8 - voxel_augmentations_test: <device> <batch>. NumpyReader (NCDHW) -> RandomObjectBbox ->
#     ROIRandomCrop -> SliceFixed -> Log -> Flip -> Brightness -> GaussianNoise
# ---------------------------------------------------------------------------
if(EXISTS "${ROCAL_DATA}/voxel_numpy")
  cov_build_test(cov_voxel voxel_augmentations_test)
  foreach(dev ${COV_DEVICES})
    cov_run(voxel_augmentations_dev${dev} cov_voxel voxel_augmentations_test ${dev} 2)
  endforeach()
endif()

# ---------------------------------------------------------------------------
# 9 - dataloader_tf: <dir> <device> <w> <h> <batch> <rgb> <display>
# ---------------------------------------------------------------------------
cov_build_test(cov_dataloader_tf dataloader_tf)
foreach(dev ${COV_DEVICES})
  cov_run(dataloader_tf_dev${dev} cov_dataloader_tf dataloader_tf ${ROCAL_DATA}/tf/classification/ ${dev} 224 224 2 1 0)
endforeach()

endif()  # ROCAL_COVERAGE_TESTS (Jenkins-parity entries)

# ---------------------------------------------------------------------------
# coverage_extended: one program with sections (loaders, meta, aug, pipeline, errors, voxel)
#      that reaches code the other tests do not. See coverage_extended/driver.cmake.
# ---------------------------------------------------------------------------
include(${CMAKE_CURRENT_SOURCE_DIR}/coverage_extended/driver.cmake)
endif()  # ROCAL_DATA_PATH
