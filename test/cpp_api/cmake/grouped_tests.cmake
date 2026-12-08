#[[
Ported from rocm-libraries/projects/rpp/utilities/test/cmake/grouped_tests.cmake (same rationale:
one CTest test per GTest suite, i.e. per operator, rather than one per case -- per-case
registration spends most of its time on process start and rocAL context create/teardown, which
Phase 0's audit (TESTING.md) already found to be the dominant cost of this suite's legacy
full-matrix shell driver). See cmake/grouped_tests_impl.cmake for the actual discovery logic.

Per the revamp plan Sec 2.2, a per-case option is still offered (ROCAL_TEST_CTEST_PER_CASE in
CMakeLists.txt) so a GPU fault takes down one case rather than the whole suite, when that
isolation is worth the extra process-launch overhead.
]]

set(ROCAL_GROUPED_TESTS_IMPL "${CMAKE_CURRENT_LIST_DIR}/grouped_tests_impl.cmake"
    CACHE INTERNAL "Script that turns --gtest_list_tests output into add_test() calls")

# rocal_discover_grouped_tests(<target> [TIMEOUT <seconds>] [WORKING_DIRECTORY <dir>])
function(rocal_discover_grouped_tests TARGET)
    cmake_parse_arguments(_arg "" "TIMEOUT;WORKING_DIRECTORY" "" ${ARGN})

    if(NOT _arg_TIMEOUT)
        set(_arg_TIMEOUT 900)
    endif()
    if(NOT _arg_WORKING_DIRECTORY)
        set(_arg_WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    endif()

    set(_testsFile "${CMAKE_CURRENT_BINARY_DIR}/${TARGET}_grouped_tests.cmake")
    set(_includeFile "${CMAKE_CURRENT_BINARY_DIR}/${TARGET}_grouped_include.cmake")

    add_custom_command(
        TARGET ${TARGET} POST_BUILD
        BYPRODUCTS "${_testsFile}"
        COMMAND ${CMAKE_COMMAND}
                -D "TEST_EXECUTABLE=$<TARGET_FILE:${TARGET}>"
                -D "TEST_OUTPUT_FILE=${_testsFile}"
                -D "TEST_WORKING_DIRECTORY=${_arg_WORKING_DIRECTORY}"
                -D "TEST_TIMEOUT=${_arg_TIMEOUT}"
                -P "${ROCAL_GROUPED_TESTS_IMPL}"
        VERBATIM
        COMMENT "Discovering GTest suites in ${TARGET}")

    # Indirection so that configuring before the first build still yields a CTest file. The
    # placeholder test fails loudly rather than reporting an empty, all-green run.
    file(WRITE "${_includeFile}"
        "if(EXISTS \"${_testsFile}\")\n"
        "  include(\"${_testsFile}\")\n"
        "else()\n"
        "  add_test(${TARGET}_NOT_BUILT ${TARGET}_NOT_BUILT)\n"
        "endif()\n")

    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_includeFile}")
endfunction()
