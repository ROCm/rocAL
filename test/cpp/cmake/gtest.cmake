#[[
Ported near-verbatim from rocm-libraries/projects/rpp/utilities/test/cmake/gtest.cmake (the
established convention in this monorepo per TESTING.md / the revamp plan Sec 2.2: GTest is used
by 23 of 24 rocm-libraries projects, with find_package first and a FetchContent fallback pinned
to v1.17.0). Adapted only in naming (rocal_ prefix on log messages) and the pin comment, which now
points at this project's own convention source instead of TheRock's directly, since rocAL has no
existing GTest usage of its own to be consistent with yet.
]]

# Find before fetching: an enclosing build (the rocm-libraries superbuild, or TheRock) may already
# supply one shared GoogleTest target, and fetching a second copy would redefine the `gtest`
# target and fail the configure.
if(TARGET GTest::gtest)
    message(STATUS "GoogleTest: using the GTest::gtest target already defined by the enclosing build")
    return()
endif()

find_package(GTest 1.12 QUIET)

if(GTest_FOUND)
    if(GTest_DIR)
        set(_rocal_gtest_origin "${GTest_DIR}")
    elseif(GTEST_INCLUDE_DIRS)
        set(_rocal_gtest_origin "${GTEST_INCLUDE_DIRS}")
    else()
        set(_rocal_gtest_origin "location not reported by find_package")
    endif()
    if(GTest_VERSION)
        set(_rocal_gtest_origin "${GTest_VERSION}, ${_rocal_gtest_origin}")
    endif()
    message(STATUS "GoogleTest: provided by find_package (${_rocal_gtest_origin})")
    unset(_rocal_gtest_origin)
else()
    message(STATUS "GoogleTest: not found by find_package; fetching the pinned v1.17.0")

    include(FetchContent)

    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

    # These postdate this suite's 3.14 floor, so they are opt-in by version.
    set(_rocal_gtest_declare_args "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        list(APPEND _rocal_gtest_declare_args OVERRIDE_FIND_PACKAGE DOWNLOAD_EXTRACT_TIMESTAMP FALSE)
    endif()
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
        list(APPEND _rocal_gtest_declare_args SYSTEM)
    endif()

    FetchContent_Declare(GTest
        URL      https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
        URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
        ${_rocal_gtest_declare_args})

    # Must be static on Windows: gmock's class-static members lack __declspec(dllexport), so a
    # shared gmock_main.dll fails to link. Harmless elsewhere.
    set(_rocal_gtest_old_build_shared_libs ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_MakeAvailable(GTest)
    set(BUILD_SHARED_LIBS ${_rocal_gtest_old_build_shared_libs})
    unset(_rocal_gtest_old_build_shared_libs)
    unset(_rocal_gtest_declare_args)

    # googletest exports plain target names; consumers expect the FindGTest-style aliases.
    foreach(_lib gtest gtest_main gmock gmock_main)
        if(TARGET ${_lib} AND NOT TARGET GTest::${_lib})
            add_library(GTest::${_lib} ALIAS ${_lib})
        endif()
    endforeach()

    message(STATUS "GoogleTest: fetched into ${gtest_SOURCE_DIR}")
endif()
