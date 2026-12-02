/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Trimmed from RPP's utilities/test/src/framework/tolerance.hpp to this slice's single dtype
// (U8). Because this slice calls the exact same rppt_* kernel on both sides of the comparison
// (RunOp via rocAL's graph -> RPP bridge, CallRpp directly -- see tensor_setup.hpp), a real,
// correctly-marshalled case is expected to be bit-exact: there is no second, independently
// -implemented oracle to disagree with it on rounding. Any nonzero tolerance here is therefore
// a deliberate, commented concession to something RPP itself rounds in a way that differs by
// call path (e.g. Gaussian's float-accumulate-then-truncate kernel can differ by its last bit
// depending on vectorized vs scalar dispatch chosen by shape), not an acknowledgment of expected
// disagreement about *correctness*.

#ifndef ROCAL_TEST_TOLERANCE_H
#define ROCAL_TEST_TOLERANCE_H

namespace rocaltest {

// abs: max allowed |actual - expected| per element, in output units (U8 counts).
// relMismatchFraction: max allowed fraction of elements that may exceed `abs` before the whole
// comparison is still reported as a failure (0 => every element must be within `abs`).
struct Tolerance {
    double abs = 0.0;
    double relMismatchFraction = 0.0;
};

inline constexpr Tolerance kExact{0.0, 0.0};

// One LSB of rounding slack, allowed on up to 0.1% of elements -- for ops whose RPP kernel
// accumulates in float and rounds (Gaussian filter's separable convolution; Remap/WarpAffine's
// bilinear interpolation; CropMirrorNormalize's (x-mean)/std*multiplier+offset).
inline constexpr Tolerance kRoundingTolerance{1.0, 0.001};

}  // namespace rocaltest

#endif  // ROCAL_TEST_TOLERANCE_H
