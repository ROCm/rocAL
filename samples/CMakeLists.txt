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

project(rocal-samples)

# make test with CTest
enable_testing()
include(CTest)

# find rocAL
find_library(ROCAL_LIBRARY NAMES rocal HINTS ${ROCM_PATH}/lib)
find_path(ROCAL_INCLUDE_DIR NAMES rocal_api.h PATHS ${ROCM_PATH}/include/rocal)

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

message("-- ${BoldBlue}Sample apps backend set to -- ${BACKEND}${ColourReset}")

if("${BACKEND}" STREQUAL "HIP")
  set(ROCAL_SAMPLES_DEVICE 1)
else()
  message("-- ${Yellow}Warning: Skipping GPU sample smoke tests")
  set(ROCAL_SAMPLES_DEVICE 0)
endif()

# Tests need the tiny image dataset used by performance_tests{,_with_depth}. In a normal
# /opt/rocm install it lives under /opt/rocm/share/rocal/test/data. When building against a
# local install prefix, use the same prefix so the test data path is resolvable without
# /opt/rocm. Same convention as tests/cpp_api/CMakeLists.txt.
if(CMAKE_INSTALL_PREFIX AND EXISTS "${CMAKE_INSTALL_PREFIX}/share/rocal/test/data/images/AMD-tinyDataSet")
    set(ROCAL_TEST_DATA_PATH ${CMAKE_INSTALL_PREFIX}/share/rocal/test/data)
else()
    set(ROCAL_TEST_DATA_PATH ${ROCM_PATH}/share/rocal/test/data)
endif()
set(ROCAL_TEST_IMAGES ${ROCAL_TEST_DATA_PATH}/images/AMD-tinyDataSet)

# image_augmentation/external_source just need a plain folder of labeled JPEGs. Reuse Phase 1's
# synthetic generator (test/fixtures/generate_jpeg_folder.py, rocal-test-suite-revamp-plan.md
# Sec 3.2 "Input data: synthetic from the start") instead of depending on ROCAL_DATA_PATH or any
# external dataset -- same rationale as test/cpp_api/CMakeLists.txt's own op-test fixture.
find_package(Python3 QUIET COMPONENTS Interpreter)
set(ROCAL_SAMPLES_FIXTURE_DIR ${CMAKE_CURRENT_BINARY_DIR}/fixtures/images)
set(ROCAL_SAMPLES_HAVE_FIXTURE FALSE)
if(Python3_FOUND)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../test/fixtures/generate_jpeg_folder.py"
                "${ROCAL_SAMPLES_FIXTURE_DIR}"
                --width 64 --height 64
        RESULT_VARIABLE _rocal_samples_fixture_result)
    if(_rocal_samples_fixture_result EQUAL 0)
        set(ROCAL_SAMPLES_HAVE_FIXTURE TRUE)
    else()
        message(WARNING "rocal-samples: generate_jpeg_folder.py failed (likely missing Pillow, "
                        "pip install Pillow); image_augmentation/external_source smoke tests "
                        "will be skipped")
    endif()
else()
    message(WARNING "rocal-samples: Python3 interpreter not found; "
                    "image_augmentation/external_source smoke tests will be skipped")
endif()

# --------------------------------------------------------------------------------------------
# Full-runtime smoke tests: these already have (or now have, via the synthetic fixture above) a
# working input, so the smoke test actually runs the sample end to end, not just compiles it.
# --------------------------------------------------------------------------------------------

# samples_performance_tests_cpu/gpu -- same app/args as tests/cpp_api/CMakeLists.txt's own
# performance_tests_cpu/gpu (which still exist there -- tests/cpp_api/ is left untouched, this
# samples/ tree is an independent, fully-duplicated copy, not a move). Prefixed with "samples_"
# to avoid a CTest duplicate-test-name clash with those legacy entries, since both subdirectories
# are built in the same CMake project. Not a correctness test (throughput benchmark), hence
# "smoke" here means "still runs to completion without crashing", same bar the legacy entry
# already held it to.
add_test(
  NAME
    samples_performance_tests_cpu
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
  add_test(NAME samples_performance_tests_gpu
                COMMAND performance_tests
                ${ROCAL_TEST_IMAGES} 224 224 1 16 1
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/performance_tests)
endif()

# samples_performance_tests_with_depth_cpu/gpu -- same note as above.
add_test(
  NAME
    samples_performance_tests_with_depth_cpu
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
  add_test(NAME samples_performance_tests_with_depth_gpu
                COMMAND performance_tests_with_depth
                ${ROCAL_TEST_IMAGES} 224 224 1 1 1 1
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/performance_tests_with_depth)
endif()

# image_augmentation_smoke -- args: <folder> <device> <decode_w> <decode_h> <decoder_mode>
# <rgb> <display>. display is forced to 0: common/image_output.h already falls back to
# cv::imwrite whenever ENABLE_OPENCV_HIGHGUI isn't compiled in, but an explicit 0 here keeps
# this smoke test from ever depending on that build flag to stay non-interactive.
if(ROCAL_SAMPLES_HAVE_FIXTURE)
  add_test(
    NAME
      image_augmentation_smoke
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/image_augmentation"
                                "${CMAKE_CURRENT_BINARY_DIR}/image_augmentation"
              --build-generator "${CMAKE_GENERATOR}"
              --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
              --test-command "image_augmentation"
              ${ROCAL_SAMPLES_FIXTURE_DIR} ${ROCAL_SAMPLES_DEVICE} 64 64 0 1 0
  )
else()
  add_test(
    NAME
      image_augmentation_smoke
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/image_augmentation"
                                "${CMAKE_CURRENT_BINARY_DIR}/image_augmentation"
              --build-generator "${CMAKE_GENERATOR}"
              --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
  )
endif()

# external_source_smoke -- args: <folder> <device> <decode_w> <decode_h> <batch_size> <rgb>
# <display>. Same display=0 rationale as above. Unlike image_augmentation (which hands the
# folder to rocAL's own, subdirectory-aware file-source reader), external_source does its own
# flat, non-recursive opendir()/readdir() scan for regular files -- so it needs the fixture's
# class_0/ subfolder directly, not its labeled-folder parent.
if(ROCAL_SAMPLES_HAVE_FIXTURE)
  add_test(
    NAME
      external_source_smoke
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/external_source"
                                "${CMAKE_CURRENT_BINARY_DIR}/external_source"
              --build-generator "${CMAKE_GENERATOR}"
              --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
              --test-command "external_source"
              ${ROCAL_SAMPLES_FIXTURE_DIR}/class_0/ ${ROCAL_SAMPLES_DEVICE} 64 64 2 1 0
  )
else()
  add_test(
    NAME
      external_source_smoke
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
              --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/external_source"
                                "${CMAKE_CURRENT_BINARY_DIR}/external_source"
              --build-generator "${CMAKE_GENERATOR}"
              --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
  )
endif()

# --------------------------------------------------------------------------------------------
# Build-only smoke tests: these need an input format with no synthetic generator yet (CIFAR-10
# binary, TFRecord, numpy NCDHW) or an external dataset (audio) -- see samples/README.md.
# Compiling and linking is still a real, useful signal (catches API drift against librocal.so),
# so --build-and-test with no --test-command is used to get that signal without pretending to
# runtime-verify these. Writing the missing generators is Phase 4 scope
# (rocal-test-suite-revamp-plan.md Sec 3.5), not this move.
# --------------------------------------------------------------------------------------------

add_test(
  NAME
    audio_tests_builds
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/audio_tests"
                              "${CMAKE_CURRENT_BINARY_DIR}/audio_tests"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
)

add_test(
  NAME
    multiple_dataloaders_test_builds
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/multiple_dataloaders_test"
                              "${CMAKE_CURRENT_BINARY_DIR}/multiple_dataloaders_test"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
)

add_test(
  NAME
    voxel_augmentations_test_builds
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/voxel_augmentations_test"
                              "${CMAKE_CURRENT_BINARY_DIR}/voxel_augmentations_test"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
)

# dataloader/dataloader_tf are already known non-functional today (see tests/cpp_api's own
# "TBD - ... non-functional" comments, carried forward in their READMEs) -- still registered
# build-only so API drift is still caught, same as the three above.
add_test(
  NAME
    dataloader_builds
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/dataloader"
                              "${CMAKE_CURRENT_BINARY_DIR}/dataloader"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
)

add_test(
  NAME
    dataloader_tf_builds
  COMMAND
    "${CMAKE_CTEST_COMMAND}"
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/dataloader_tf"
                              "${CMAKE_CURRENT_BINARY_DIR}/dataloader_tf"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
)
