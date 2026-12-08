/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// test_coverage_for_3_non-rpp_ops plan: PythonFunction is the third of the revamp plan's three
// documented no-rppt_*-oracle ops (§2.4), but unlike UniformDistribution/NormalDistribution it is
// not actually testable for its real contract on this build at all -- confirmed via `nm -D` on
// the installed librocal.so (no Py_*/PyObject/PyCallable/rocal_process_python_function symbols
// present), which is itself a consequence of PythonFunctionNode's whole implementation
// (node_python_function.cpp) being compiled only under `#ifdef ROCAL_PYTHON_FUNCTION`, a CMake
// option that defaults OFF (comment in rocAL's own CMakeLists.txt: enabling it "leaves unresolved
// CPython symbols in librocal.so" unless Python/pybind11 are linked in too).
//
// Agreed scope (python_function_scope decision, test_coverage_for_3_non-rpp_ops plan): this file
// is a thin build-config smoke test only, not a contract test -- it confirms that
// rocalPythonFunction() fails *the way the disabled-build guard is supposed to make it fail*
// (rocal_api_augmentation.cpp's `#else` branch: THROW(...) caught by ROCAL_HANDLE_EXCEPTION,
// surfaced via rocalGetStatus()/rocalGetErrorMessage(), exactly like every other error in this
// suite -- not a crash, not a silent no-op). It deliberately does NOT attempt to exercise an
// actual Python callback: that only makes sense once a future Python-side phase of this revamp
// builds rocAL with -DROCAL_PYTHON_FUNCTION=ON and links in a real interpreter, which is out of
// this plan's scope entirely.
//
// NOTE for whoever next touches this file: if rocAL is ever rebuilt here with
// -DROCAL_PYTHON_FUNCTION=ON, this specific test will start failing (rocalPythonFunction would
// then attempt the real call and fail for a different, unrelated reason -- most likely an invalid
// function_id, since none is a real `id(python_function)` value) -- that failure would mean this
// file needs to be revisited for the newly-enabled build, not that rocAL itself regressed.

#include <gtest/gtest.h>

#include <string>

#include "framework/config_param.hpp"
#include "framework/tensor_setup.hpp"

namespace {
using namespace rocaltest;

TEST(PythonFunctionSmokeTest, DisabledBuildGuardFires) {
    const TestConfig cfg{RPP_HOST_BACKEND, Color::RGB, kDefaultSize};
    RocalPipeline p(cfg);
    RocalTensor decoded = add_reader(p, cfg);

    // function_id is a placeholder (a real one would be `id(python_function)` from the Python
    // side, which does not exist in this C++-only test binary) -- on this build it is never even
    // read: the #else branch throws before touching p_input or function_id at all.
    RocalTensor output =
        rocalPythonFunction(p.ctx(), decoded, /*is_output=*/true, /*function_id=*/0);

    EXPECT_EQ(output, nullptr)
        << "rocalPythonFunction returned a non-null tensor -- either the disabled-build guard "
           "did not fire, or this rocAL was built with -DROCAL_PYTHON_FUNCTION=ON (see this "
           "file's header comment)";

    ASSERT_NE(rocalGetStatus(p.ctx()), ROCAL_OK)
        << "rocalPythonFunction unexpectedly succeeded (status == ROCAL_OK) -- PythonFunction "
           "appears to be enabled on this build; see this file's header comment.";

    const std::string message = rocalGetErrorMessage(p.ctx());
    EXPECT_TRUE(message.find("disabled in this build") != std::string::npos ||
                message.find("ROCAL_PYTHON_FUNCTION") != std::string::npos)
        << "rocalGetErrorMessage() did not mention the expected disabled-build guard text; got: "
        << message;
}

}  // namespace
