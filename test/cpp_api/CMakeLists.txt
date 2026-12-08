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
#
# Phase 1 (staged) of the test-suite revamp (rocal-test-suite-revamp-plan.md Sec 3.2). This is a
# NEW, independent GTest suite -- it does not read from, link against, or otherwise depend on
# anything in the legacy tests/ tree. It is wired into the root build as its own add_subdirectory,
# next to (not instead of) tests/cpp_api.
#
# Scope note: this is the staged slice described in the plan -- the GTest/CMake skeleton, the
# in-process RPP-oracle machinery, the synthetic fixture generator, and 10 representative op tests
# spanning categories (not yet all 146 unit_tests.cpp switch cases, and not yet the other 21
# legacy CTest entries -- see TESTING.md).
#
cmake_minimum_required(VERSION 3.14)

# ROCm path (mirrors the root CMakeLists.txt's own convention, so this tree configures the same
# way whether built standalone or as part of the top-level rocAL build). This, and the compiler
# override just below, MUST run before project() -- CMake's compiler detection happens inside
# project(), so setting CMAKE_CXX_COMPILER afterward (as a plain subdirectory add_subdirectory()
# would normally do, deferring to the already-detected top-level compiler) has no effect on this
# standalone configure. When this file is instead pulled in via the root CMakeLists.txt's
# add_subdirectory(test/cpp_api), CMAKE_CXX_COMPILER is already set to the same value by the time
# project() below runs, so the `if(NOT DEFINED ...)` guard makes this a no-op there, as intended.
if(DEFINED ENV{ROCM_PATH})
    set(ROCM_PATH $ENV{ROCM_PATH} CACHE PATH "Default ROCm installation path")
elseif(ROCM_PATH)
    message("-- INFO:ROCM_PATH Set -- ${ROCM_PATH}")
else()
    set(ROCM_PATH /opt/rocm CACHE PATH "Default ROCm installation path")
endif()
if(NOT DEFINED CMAKE_CXX_COMPILER AND EXISTS "${ROCM_PATH}/lib/llvm/bin/amdclang++")
    set(CMAKE_C_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang)
    set(CMAKE_CXX_COMPILER ${ROCM_PATH}/lib/llvm/bin/amdclang++)
endif()

project(rocal-cpp-test CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH}/lib/cmake)

# ---- rocAL (the system under test) -----------------------------------------------------------
find_library(ROCAL_LIBRARY NAMES rocal HINTS ${ROCM_PATH}/lib)
find_path(ROCAL_INCLUDE_DIR NAMES rocal_api.h PATHS ${ROCM_PATH}/include/rocal)
if(NOT ROCAL_LIBRARY OR NOT ROCAL_INCLUDE_DIR)
    message(WARNING "rocal-cpp-test requires rocAL (librocal + rocal_api.h); not found under "
                    "${ROCM_PATH}. This test tree will not be configured.")
    return()
endif()

# ---- RPP (the oracle, Sec 2.4 of the plan) ----------------------------------------------------
# rocAL already links RPP directly (rocAL/cmake/FindAMDRPP.cmake), so this reuses the same
# install rather than adding a new dependency; it just also calls the exported rppt_* symbols
# a second time, directly, bypassing rocAL's graph layer.
find_library(RPP_LIBRARY NAMES rpp HINTS ${ROCM_PATH}/lib)
find_path(RPP_INCLUDE_DIR NAMES rpp/rpp.h PATHS ${ROCM_PATH}/include)
if(NOT RPP_LIBRARY OR NOT RPP_INCLUDE_DIR)
    message(WARNING "rocal-cpp-test requires RPP (librpp + rpp/rpp.h) as its oracle; not found "
                    "under ${ROCM_PATH}. This test tree will not be configured.")
    return()
endif()

set(RPP_BACKEND_HIP_FOUND 0)
if(EXISTS ${ROCM_PATH}/include/rpp/rpp_backend.h)
    file(READ ${ROCM_PATH}/include/rpp/rpp_backend.h RPP_BACKEND_FILE)
    string(REGEX MATCH "RPP_BACKEND_HIP ([0-9]*)" _ ${RPP_BACKEND_FILE})
    set(RPP_BACKEND_HIP_FOUND ${CMAKE_MATCH_1})
endif()

set(ROCAL_CPP_TEST_HIP_AVAILABLE OFF)
if(RPP_BACKEND_HIP_FOUND)
    find_package(HIP QUIET)
    if(HIP_FOUND)
        set(ROCAL_CPP_TEST_HIP_AVAILABLE ON)
        message("-- rocal-cpp-test: HIP backend available -- grid includes HIP_* cases")
    else()
        message("-- rocal-cpp-test: RPP was built with HIP support, but HIP was not found here "
                "-- grid is HOST-only")
    endif()
else()
    message("-- rocal-cpp-test: RPP has no HIP backend in this install -- grid is HOST-only")
endif()

include(cmake/gtest.cmake)
include(cmake/grouped_tests.cmake)

enable_testing()
include(GoogleTest)
include(CTest)

# ---- synthetic fixtures (Sec 2.5 / Sec 3.2 "Input data: synthetic from the start") -------------
# Generated at configure time into the build directory, per the plan: nothing committed as a
# binary blob, nothing downloaded, no dependency on ROCAL_DATA_PATH. Default size matches
# framework/config_param.hpp's presets::kDefaultSize (2 images per batch, 48x36).
find_package(Python3 QUIET COMPONENTS Interpreter)
if(NOT Python3_Interpreter_FOUND)
    message(WARNING "rocal-cpp-test requires python3 (+ Pillow) to generate its fixtures; not "
                    "found. This test tree will not be configured.")
    return()
endif()

set(ROCAL_CPP_TEST_FIXTURE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
set(ROCAL_CPP_TEST_FIXTURE_RGB_DIR "${ROCAL_CPP_TEST_FIXTURE_ROOT}/rgb")
set(ROCAL_CPP_TEST_FIXTURE_GRAY_DIR "${ROCAL_CPP_TEST_FIXTURE_ROOT}/gray")
set(ROCAL_CPP_TEST_FIXTURE_WIDTH 48)
set(ROCAL_CPP_TEST_FIXTURE_HEIGHT 36)

execute_process(
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/generate_jpeg_folder.py"
            "${ROCAL_CPP_TEST_FIXTURE_RGB_DIR}"
            --width ${ROCAL_CPP_TEST_FIXTURE_WIDTH} --height ${ROCAL_CPP_TEST_FIXTURE_HEIGHT}
    RESULT_VARIABLE _rocal_fixture_rgb_result)
execute_process(
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/generate_jpeg_folder.py"
            "${ROCAL_CPP_TEST_FIXTURE_GRAY_DIR}"
            --width ${ROCAL_CPP_TEST_FIXTURE_WIDTH} --height ${ROCAL_CPP_TEST_FIXTURE_HEIGHT}
            --grayscale
    RESULT_VARIABLE _rocal_fixture_gray_result)
if(NOT _rocal_fixture_rgb_result EQUAL 0 OR NOT _rocal_fixture_gray_result EQUAL 0)
    message(WARNING "rocal-cpp-test: generate_jpeg_folder.py failed (rgb=${_rocal_fixture_rgb_result} "
                    "gray=${_rocal_fixture_gray_result}); likely missing Pillow "
                    "(pip install Pillow). This test tree will not be configured.")
    return()
endif()

# ---- pipeline-lifecycle fixture (port_21_legacy_ctest_entries plan) ---------------------------
# A second, separate synthetic fixture for the basic_test/dataloader_multithread/
# serialization_test/checkpoint ports: these exercise multi-iteration pipeline lifecycle
# behavior (epoch counts, sharding completeness, serialize/restore identity), which needs a
# multi-class, exactly-known-count dataset -- unlike the single-class/5-image fixture above,
# which is sized for one-shot op-vs-RPP-oracle pixel comparisons. Deliberately still synthetic
# (not data/images/AMD-tinyDataSet's 256 real JPEGs): reusing real photos here would reintroduce
# the real-photo-decode slowness already on file in TESTING.md, and a small deterministic set
# makes "assert exactly N images processed" precise instead of tied to an external dataset's
# current size. 3 classes x 8 images = 24 total, chosen to divide evenly by every group's batch
# size (basic_test's 4, dataloader_multithread's 2 shards x 4, checkpoint's 15-iteration
# checkpoint point at batch 1 still leaves 9 more to run afterward) without tripping the ~1s
# loader-thread sleep behavior noted (and deliberately deferred) elsewhere in TESTING.md.
set(ROCAL_CPP_TEST_PIPELINE_FIXTURE_DIR "${ROCAL_CPP_TEST_FIXTURE_ROOT}/pipeline")
# 64x64, not the op-suite fixture's 48x36: HWRocJpegDecoder::decode_info() (rocjpeg_decoder.cpp)
# unconditionally rejects any image under 64x64 in either dimension before attempting hardware
# decode (`if (widths[0] < 64 || heights[0] < 64) return Status::CONTENT_DECODE_FAILED;`) --
# confirmed to be the actual, sole reason BasicPipelineRocJpegTest failed at 48x36, see TESTING.md
# and this test's own file comment. 64x64 is the smallest square size that clears that floor.
set(ROCAL_CPP_TEST_PIPELINE_FIXTURE_WIDTH 64)
set(ROCAL_CPP_TEST_PIPELINE_FIXTURE_HEIGHT 64)
set(ROCAL_CPP_TEST_PIPELINE_FIXTURE_NUM_CLASSES 3)
set(ROCAL_CPP_TEST_PIPELINE_FIXTURE_IMAGES_PER_CLASS 8)
math(EXPR ROCAL_CPP_TEST_PIPELINE_FIXTURE_TOTAL_IMAGES
    "${ROCAL_CPP_TEST_PIPELINE_FIXTURE_NUM_CLASSES} * ${ROCAL_CPP_TEST_PIPELINE_FIXTURE_IMAGES_PER_CLASS}")

execute_process(
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/generate_jpeg_folder.py"
            "${ROCAL_CPP_TEST_PIPELINE_FIXTURE_DIR}"
            --width ${ROCAL_CPP_TEST_PIPELINE_FIXTURE_WIDTH}
            --height ${ROCAL_CPP_TEST_PIPELINE_FIXTURE_HEIGHT}
            --num-classes ${ROCAL_CPP_TEST_PIPELINE_FIXTURE_NUM_CLASSES}
            --images-per-class ${ROCAL_CPP_TEST_PIPELINE_FIXTURE_IMAGES_PER_CLASS}
    RESULT_VARIABLE _rocal_pipeline_fixture_result)
if(NOT _rocal_pipeline_fixture_result EQUAL 0)
    message(WARNING "rocal-cpp-test: generate_jpeg_folder.py (pipeline fixture) failed "
                    "(${_rocal_pipeline_fixture_result}); likely missing Pillow "
                    "(pip install Pillow). This test tree will not be configured.")
    return()
endif()

# ---- the test binary --------------------------------------------------------------------------
file(GLOB_RECURSE ROCAL_CPP_TEST_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/tests/*.cpp)

if(NOT ROCAL_CPP_TEST_SOURCES)
    message(FATAL_ERROR "No test sources found under ${CMAKE_CURRENT_SOURCE_DIR}/src/tests")
endif()

add_executable(rocal_cpp_tests ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp ${ROCAL_CPP_TEST_SOURCES})
target_include_directories(rocal_cpp_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${ROCAL_INCLUDE_DIR}
    ${RPP_INCLUDE_DIR})
target_compile_definitions(rocal_cpp_tests PRIVATE
    ROCAL_CPP_TEST_FIXTURE_RGB_DIR="${ROCAL_CPP_TEST_FIXTURE_RGB_DIR}/"
    ROCAL_CPP_TEST_FIXTURE_GRAY_DIR="${ROCAL_CPP_TEST_FIXTURE_GRAY_DIR}/"
    ROCAL_CPP_TEST_PIPELINE_FIXTURE_DIR="${ROCAL_CPP_TEST_PIPELINE_FIXTURE_DIR}/"
    ROCAL_CPP_TEST_PIPELINE_FIXTURE_WIDTH=${ROCAL_CPP_TEST_PIPELINE_FIXTURE_WIDTH}
    ROCAL_CPP_TEST_PIPELINE_FIXTURE_HEIGHT=${ROCAL_CPP_TEST_PIPELINE_FIXTURE_HEIGHT}
    ROCAL_CPP_TEST_PIPELINE_FIXTURE_NUM_CLASSES=${ROCAL_CPP_TEST_PIPELINE_FIXTURE_NUM_CLASSES}
    ROCAL_CPP_TEST_PIPELINE_FIXTURE_IMAGES_PER_CLASS=${ROCAL_CPP_TEST_PIPELINE_FIXTURE_IMAGES_PER_CLASS}
    ROCAL_CPP_TEST_PIPELINE_FIXTURE_TOTAL_IMAGES=${ROCAL_CPP_TEST_PIPELINE_FIXTURE_TOTAL_IMAGES})
target_link_libraries(rocal_cpp_tests PRIVATE ${ROCAL_LIBRARY} ${RPP_LIBRARY} GTest::gtest)

if(ROCAL_CPP_TEST_HIP_AVAILABLE)
    target_include_directories(rocal_cpp_tests PRIVATE ${HIP_INCLUDE_DIRS} ${HIP_INCLUDE_DIRS}/hip)
    target_link_libraries(rocal_cpp_tests PRIVATE ${HIP_LIBRARIES})
    target_compile_definitions(rocal_cpp_tests PRIVATE ROCAL_CPP_TEST_HIP_AVAILABLE=1)
endif()

# src/main.cpp provides main() (it installs the suite's own reporter), so gtest_main is not used.
target_compile_options(rocal_cpp_tests PRIVATE -Wall)

# One CTest test per GTest suite (per operator) by default; see cmake/grouped_tests.cmake. A
# per-case option is also offered, per the plan Sec 2.2 ("a per-case option so a GPU fault takes
# down one case rather than the whole suite").
option(ROCAL_TEST_CTEST_PER_CASE "Register one CTest test per GTest case (slow: one process each)" OFF)
if(ROCAL_TEST_CTEST_PER_CASE)
    gtest_discover_tests(rocal_cpp_tests)
else()
    rocal_discover_grouped_tests(rocal_cpp_tests)
endif()

# Installed next to the ROCm libraries, so librocal/librpp/HIP resolve from ../lib, per the plan
# Sec 2.2 ("Install the test binary ... This is what lets QA and TheRock run the suite without a
# source checkout. rocAL has no equivalent today.").
include(GNUInstallDirs)
set_target_properties(rocal_cpp_tests PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
install(TARGETS rocal_cpp_tests RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT test)
