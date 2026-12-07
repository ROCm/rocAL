/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Trimmed from RPP's utilities/test/src/framework/compare.hpp to this slice's one shape: a dense
// NHWC uint8 image batch, full ROI (Sec 3.1's scope note: partial-ROI ND/voxel comparison is not
// ported -- this slice's TestConfig only ever has Roi::Full). See tolerance.hpp for what `tol`
// means.

#ifndef ROCAL_TEST_COMPARE_H
#define ROCAL_TEST_COMPARE_H

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "tolerance.hpp"

namespace rocaltest {

inline constexpr std::size_t kMaxReportedMismatches = 8;

// Accumulates out-of-tolerance elements over a dense uint8 buffer pair, capping how much detail
// gets rendered into the GTest failure message (reporter.hpp also caps lines defensively, but
// capping here keeps a 48x36x3 image's worth of mismatches from flooding memory before that).
class Mismatches {
   public:
    void add(std::size_t index, unsigned n, unsigned h, unsigned w, unsigned c,
              unsigned channels, std::uint8_t actual, std::uint8_t expected) {
        ++count_;
        if (detail_.size() >= kMaxReportedMismatches) return;
        (void)index;
        std::ostringstream oss;
        oss << "  [n=" << n << " h=" << h << " w=" << w << " c=" << c << "] actual=" << +actual
            << " expected=" << +expected << " (|diff|=" << std::abs(int(actual) - int(expected))
            << ")";
        (void)channels;
        detail_.push_back(oss.str());
    }

    std::size_t count() const { return count_; }

    std::string render(std::size_t totalElements) const {
        std::ostringstream oss;
        oss << count_ << " of " << totalElements << " elements out of tolerance ("
            << (100.0 * static_cast<double>(count_) / static_cast<double>(totalElements))
            << "%):\n";
        for (const std::string& d : detail_) oss << d << "\n";
        if (count_ > detail_.size()) oss << "  ... +" << (count_ - detail_.size()) << " more\n";
        return oss.str();
    }

   private:
    std::size_t count_ = 0;
    std::vector<std::string> detail_;
};

// Compares two dense NHWC uint8 buffers of identical logical shape [n, h, w, c] element by
// element against `tol`. Returns an AssertionResult so EXPECT_TENSOR_NEAR reads like any other
// GTest predicate assertion.
inline ::testing::AssertionResult compare_nhwc_u8(const std::uint8_t* actual,
                                                   const std::uint8_t* expected, unsigned n,
                                                   unsigned h, unsigned w, unsigned c,
                                                   const Tolerance& tol) {
    const std::size_t total = std::size_t(n) * h * w * c;
    Mismatches mismatches;
    std::size_t idx = 0;
    for (unsigned ni = 0; ni < n; ++ni)
        for (unsigned hi = 0; hi < h; ++hi)
            for (unsigned wi = 0; wi < w; ++wi)
                for (unsigned ci = 0; ci < c; ++ci, ++idx) {
                    const int diff = std::abs(int(actual[idx]) - int(expected[idx]));
                    if (double(diff) > tol.abs) mismatches.add(idx, ni, hi, wi, ci, c,
                                                                 actual[idx], expected[idx]);
                }

    const double mismatchFraction =
        total == 0 ? 0.0 : static_cast<double>(mismatches.count()) / static_cast<double>(total);
    if (mismatchFraction <= tol.relMismatchFraction) return ::testing::AssertionSuccess();

    return ::testing::AssertionFailure() << mismatches.render(total);
}

// Compares two flat scalar/reduction buffers (e.g. TensorMin/Max/Mean/StdDev/Sum's per-sample,
// per-channel results) element by element against `tol`. T is whatever the op's own output
// element type is (std::uint8_t for Min/Max, float for Mean/StdDev/Sum) -- both sides are widened
// to double for the comparison so the same function works for either. Mirrors
// compare_nhwc_u8 above, just without the [n,h,w,c] indexing (there isn't one -- see
// tensor_setup.hpp's ReductionTensor).
template <typename T>
inline ::testing::AssertionResult compare_scalars(const T* actual, const T* expected,
                                                   std::size_t count, const Tolerance& tol) {
    std::size_t mismatchCount = 0;
    std::size_t shown = 0;
    std::ostringstream detail;
    for (std::size_t i = 0; i < count; ++i) {
        const double diff = std::abs(double(actual[i]) - double(expected[i]));
        if (diff > tol.abs) {
            ++mismatchCount;
            if (shown < kMaxReportedMismatches) {
                detail << "  [i=" << i << "] actual=" << double(actual[i])
                       << " expected=" << double(expected[i]) << " (|diff|=" << diff << ")\n";
                ++shown;
            }
        }
    }

    const double mismatchFraction =
        count == 0 ? 0.0 : static_cast<double>(mismatchCount) / static_cast<double>(count);
    if (mismatchFraction <= tol.relMismatchFraction) return ::testing::AssertionSuccess();

    std::ostringstream oss;
    oss << mismatchCount << " of " << count << " elements out of tolerance:\n" << detail.str();
    if (mismatchCount > shown) oss << "  ... +" << (mismatchCount - shown) << " more\n";
    return ::testing::AssertionFailure() << oss.str();
}

}  // namespace rocaltest

// actual/expected: const uint8_t*; n,h,w,c: unsigned; tol: const Tolerance&.
#define EXPECT_TENSOR_NEAR(actual, expected, n, h, w, c, tol) \
    EXPECT_TRUE(::rocaltest::compare_nhwc_u8((actual), (expected), (n), (h), (w), (c), (tol)))

// actual/expected: const T* (T = std::uint8_t or float); count: std::size_t; tol: const
// Tolerance&.
#define EXPECT_SCALAR_NEAR(actual, expected, count, tol) \
    EXPECT_TRUE(::rocaltest::compare_scalars((actual), (expected), (count), (tol)))

#endif  // ROCAL_TEST_COMPARE_H
