################################################################################
#
# MIT License
#
# Copyright (c) 2024 - 2025 Advanced Micro Devices, Inc.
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

project(rocal-pybind-test)

# make test with CTest
enable_testing()
include(CTest)

# ROCM Path
if(DEFINED ENV{ROCM_PATH})
  set(ROCM_PATH $ENV{ROCM_PATH} CACHE PATH "Default ROCm installation path")
elseif(ROCM_PATH)
  message("-- ${PROJECT_NAME} INFO:ROCM_PATH Set -- ${ROCM_PATH}")
else()
  set(ROCM_PATH /opt/rocm CACHE PATH "Default ROCm installation path")
endif()

set(Python3_FIND_VIRTUALENV FIRST)
find_package(Python3 QUIET)

set(ROCAL_PYBIND_SCRIPTS OFF)
if(EXISTS "${ROCM_PATH}/lib/amd/rocal")
  set(ROCAL_PYBIND_SCRIPTS ON)
endif()

# OpenVX Tests
if(Python3_FOUND AND ROCAL_PYBIND_SCRIPTS)
  message("-- ${PROJECT_NAME}: rocAL Pybind found at ${ROCM_PATH}/lib/amd/rocal")
  # 1 - decoders test
  add_test(NAME rocal_pybind_test_decoders
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/decoders_test.py
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  set_property(TEST rocal_pybind_test_decoders PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
  # 2 - functions test
  add_test(NAME rocal_pybind_test_functions
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/functions_test.py
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  set_property(TEST rocal_pybind_test_functions PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
  # 3 - pipelines test
  add_test(NAME rocal_pybind_test_pipelines
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/pipelines_test.py
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  set_property(TEST rocal_pybind_test_pipelines PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
  # 4 - randoms test
  add_test(NAME rocal_pybind_test_randoms
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/randoms_test.py
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  set_property(TEST rocal_pybind_test_randoms PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
  # 5 - readers test
  add_test(NAME rocal_pybind_test_readers
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/readers_test.py
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  set_property(TEST rocal_pybind_test_readers PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
  # 6 - types test
  add_test(NAME rocal_pybind_test_types
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/types_test.py
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  set_property(TEST rocal_pybind_test_types PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
  # 7 - pipeline scope test
  add_test(NAME rocal_pybind_test_pipeline_scope
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/pipeline_scope_test.py
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  set_property(TEST rocal_pybind_test_pipeline_scope PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
  # 8 - rejected operator test
  add_test(NAME rocal_pybind_test_rejected_operator
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/rejected_operator_test.py
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  set_property(TEST rocal_pybind_test_rejected_operator PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
else()
  if(NOT Python3_FOUND)
    message("-- NOTE: rocAL pybind requires Python3 - NOT FOUND")
  endif()
  if(NOT ROCAL_PYBIND_SCRIPTS)
    message("-- NOTE: rocAL pybind requires rocal_pybind project built and installed - NOT FOUND")
  endif()
endif(Python3_FOUND AND ROCAL_PYBIND_SCRIPTS)

# Extended code coverage (python): extra tests used to raise the code coverage of librocal / rocal_pybind.
# See .agent/skills/code-coverage/SKILL.md.
# They need ROCAL_DATA_PATH (MIVisionX-data checkout) and rocal_pybind installed under ROCM_PATH.
#   * coverage_extended.py: registered whenever ROCAL_DATA_PATH is set.
#   * the Jenkins-parity python entries (numpy reader, checkpoint): off by default, -DROCAL_COVERAGE_TESTS=ON.
option(ROCAL_COVERAGE_TESTS "Register the extra rocAL code coverage python tests" OFF)
if(Python3_FOUND AND ROCAL_PYBIND_SCRIPTS AND DEFINED ENV{ROCAL_DATA_PATH})
  set(ROCAL_DATA $ENV{ROCAL_DATA_PATH}/rocal_data)
  set(PYAPI ${CMAKE_CURRENT_SOURCE_DIR}/../python_api)
  set(COV_PY_DEVICES cpu)
  if(NOT "${ROCAL_COVERAGE_NO_GPU}")
    list(APPEND COV_PY_DEVICES gpu)
  endif()

  # cov_py_test(<name> <script (relative to tests/python_api or absolute)> [args...])
  function(cov_py_test name script)
    if(NOT IS_ABSOLUTE ${script})
      set(script ${PYAPI}/${script})
    endif()
    add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${script} ${ARGN}
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_property(TEST ${name} PROPERTY ENVIRONMENT "PYTHONPATH=${ROCM_PATH}/lib:$ENV{PYTHONPATH}")
    set_property(TEST ${name} PROPERTY TIMEOUT 600)
  endfunction()

  foreach(dev ${COV_PY_DEVICES})
    if(dev STREQUAL "gpu")
      set(gpu_flag --rocal-gpu)
    else()
      set(gpu_flag --no-rocal-gpu)
    endif()
    if(ROCAL_COVERAGE_TESTS)
      cov_py_test(coverage_py_numpy_reader_${dev} numpy_reader.py
                  --image-dataset-path ${ROCAL_DATA}/numpy/ ${gpu_flag})
      cov_py_test(coverage_py_checkpoint_${dev} pipeline_checkpoint_example.py
                  ${dev} ${ROCAL_DATA}/coco/coco_10_img/images/)
    endif()
    cov_py_test(coverage_extended_py_${dev} coverage_extended.py ${dev} ${ROCAL_DATA})
    set_property(TEST coverage_extended_py_${dev} PROPERTY PASS_REGULAR_EXPRESSION "coverage_extended_py: 0 scenarios failed")
  endforeach()
endif()
