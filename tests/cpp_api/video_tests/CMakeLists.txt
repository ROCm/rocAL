################################################################################
#
# MIT License
#
# Copyright (c) 2018 - 2026 Advanced Micro Devices, Inc.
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

project(video_tests)

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/../../cmake)

find_package(AMDRPP QUIET)

# The installed rocAL is not needed when the build tree supplies both the library and the
# headers (in-tree ctest), and before `make install` the install prefix may not hold rocAL yet.
set(ROCAL_BUILD_LIBRARY "${ROCAL_VIDEO_PLUGIN_BUILD_LIB_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}rocal${CMAKE_SHARED_LIBRARY_SUFFIX}")
if(NOT (ROCAL_VIDEO_PLUGIN_BUILD_LIB_DIR AND EXISTS "${ROCAL_BUILD_LIBRARY}"
        AND ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR AND EXISTS "${ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR}/rocal_api.h"))
    # Start from the installed rocAL this test belongs to; see cmake/RocalTestRoot.cmake in the test suite.
    # The helper comes from the suite this test sits in. A test directory copied out of
    # <prefix>/share/rocal/test has no suite next to it, so it uses the one installed under ROCM_PATH.
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/RocalTestRoot.cmake OPTIONAL RESULT_VARIABLE ROCAL_TEST_ROOT_MODULE)
    if(NOT ROCAL_TEST_ROOT_MODULE)
        include(${ROCM_PATH}/share/rocal/test/cmake/RocalTestRoot.cmake OPTIONAL RESULT_VARIABLE ROCAL_TEST_ROOT_MODULE)
    endif()
    if(NOT ROCAL_TEST_ROOT_MODULE)
        message(FATAL_ERROR "${PROJECT_NAME}: RocalTestRoot.cmake not found in ../cmake or ${ROCM_PATH}/share/rocal/test/cmake. Configure the test from the rocAL test suite, or set ROCM_PATH to a rocAL install that has one")
    endif()
    rocal_test_find_rocal()
endif()

# Prefer the freshly built rocAL library directory when one is passed in.  This
# lets the video_tests binary link against the in-tree librocal.so and lets the
# runtime plugin loader find librocal_video_plugin.so next to it.
# The library is linked by full path so no other librocal on the search path can
# take its place, and the API headers come from the source tree it was built from
# (ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR). The install prefix may not hold this build
# yet, so its headers can describe a different rocAL than the one being linked.
if(ROCAL_VIDEO_PLUGIN_BUILD_LIB_DIR AND EXISTS "${ROCAL_BUILD_LIBRARY}")
    set(ROCAL_LIBRARY ${ROCAL_BUILD_LIBRARY})
    if(ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR AND EXISTS "${ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR}/rocal_api.h")
        set(ROCAL_INCLUDE_DIR ${ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR})
    elseif(ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR)
        message(FATAL_ERROR "${PROJECT_NAME}: ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR=${ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR} has no rocal_api.h")
    else()
        message(WARNING "${PROJECT_NAME}: ROCAL_VIDEO_PLUGIN_BUILD_INCLUDE_DIR is not set, so ${ROCAL_LIBRARY} is paired with the headers in ${ROCAL_INCLUDE_DIR}, which may be from a different rocAL")
    endif()
    # Make the in-tree librocal.so and librocal_video_plugin.so discoverable at
    # runtime without relying on LD_LIBRARY_PATH.
    list(APPEND CMAKE_BUILD_RPATH ${ROCAL_VIDEO_PLUGIN_BUILD_LIB_DIR})
    list(APPEND CMAKE_INSTALL_RPATH ${ROCAL_VIDEO_PLUGIN_BUILD_LIB_DIR})
endif()
message("-- ${PROJECT_NAME}: using rocAL ${ROCAL_LIBRARY} with headers from ${ROCAL_INCLUDE_DIR}")
include_directories(${ROCM_PATH}/include ${ROCAL_INCLUDE_DIR})
link_directories(${ROCM_PATH}/lib)

file(GLOB My_Source_Files ./*.cpp)
add_executable(${PROJECT_NAME} ${My_Source_Files})

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/../cmake ${ROCM_PATH}/share/rocal/test/cmake)
find_package(OpenCVComponents MODULE QUIET)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall ")
# librocal carries Python C-API symbols (PythonFunction operator); link libpython to resolve them
find_package(Python3 QUIET COMPONENTS Development.Embed)
target_link_libraries(${PROJECT_NAME} ${ROCAL_LIBRARY} $<TARGET_NAME_IF_EXISTS:Python3::Python>)
