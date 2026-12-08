/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 6 (port_remaining_op_switch_cases), 5 of 5 functions under unit_tests.cpp's case 106 --
// see tensor_min_test.cpp's header comment for the shared context.
//
// Deliberately NOT a real correctness test, and NOT routed through skip_list.hpp's normal
// ROCAL_TEST_NO_SKIP_LIST mechanism: this isn't "known to give a wrong value" (safe to
// force-run for periodic re-verification, like every other skip_list.hpp entry), it is a real
// buffer overflow if ever actually executed, on both sides of the comparison this file would
// otherwise need to make -- so GTEST_SKIP() is unconditional here, with no opt-out.
//
// rppt_tensor_sum's own dispatch (rppt_tensor_statistical_operations.cpp) reinterprets its
// destination array as Rpp64u* for a U8 source (tensor_sum_u8_u64_host / hip_exec_tensor_sum),
// not as whatever dtype the caller asked for. Two consequences, confirmed directly from source:
//  1. rocAL's own rocalTensorSum(..., output_datatype) has no way to ask for that: RocalTensorOutputType
//     (rocal_api_types.h) tops out at 4-byte types (FP32/UINT32/INT32) -- there is no 64-bit
//     option. Whatever the caller requests (unit_tests.cpp's case 106 asks for ROCAL_FP32),
//     rocAL allocates an output tensor sized for THAT dtype, then RPP writes 8-byte values into
//     it -- a 2x buffer overflow on rocAL's own allocation if this op's result is ever fetched
//     (is_output=true). Confirmed via grep that unit_tests.cpp's case 106 (the only call site
//     for rocalTensorSum in this whole repo) always passes is_output=false, so this has never
//     actually been exercised.
//  2. The *oracle* side of this file's own would-be comparison has the identical problem: this
//     slice's CallRppReduction<float> (tensor_setup.hpp) would allocate an outLen-float buffer
//     and hand it to rppt_tensor_sum, which would then write outLen Rpp64u values (2x the
//     bytes) into it regardless -- there is no way to call rppt_tensor_sum against a U8 source
//     and land the result in a buffer sized for anything other than Rpp64u (confirmed: RPP's
//     own utilities/test/src/tests/image/statistical/tensor_sum_test.cpp uses Tout=Rpp64u for
//     Tin=Rpp8u). So even the oracle call here is unsafe to make as this file's other four
//     siblings make theirs -- not merely the rocAL side.
//
// Net: there is no safe way to exercise this op's real output at all in a U8-sourced pipeline via
// the public rocAL API as it exists today. Fixing this needs a new RocalTensorOutputType value
// (e.g. ROCAL_UINT64) plumbed through rocalTensorSum's output_datatype, which is real API-level
// follow-on work, not something this test file's harness can route around. Tracked in
// TESTING.md's deferred-ops note alongside Spatter's unrelated (RNG, not buffer-size) issue.

#include <gtest/gtest.h>

namespace {

TEST(TensorSumTest, Correctness) {
    GTEST_SKIP() << "rocalTensorSum/rppt_tensor_sum has no safe U8-source call path for either "
                    "side of this comparison -- see this file's header comment. Not routed "
                    "through skip_list.hpp's ROCAL_TEST_NO_SKIP_LIST opt-out on purpose: this is "
                    "a real buffer overflow if ever executed, not a wrong-value defect.";
}

}  // namespace
