/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// port_21_legacy_ctest_entries plan: ports the legacy CTest entry unit_tests_one_hot into a
// focused, real GTest case.
//
// unit_tests_one_hot does not exercise a new op -- it invokes unit_tests.cpp's test_case=0
// (rocalResize) purely as a vehicle to reach the one-hot-label-consistency check already baked
// into unit_tests.cpp's classification-pipeline branch (lines ~1298-1322): the one-hot row for
// each sample must name the same class as its integer label, or the legacy process returns -1.
// That is a metadata/label-reader correctness check, unrelated to pixel-level op correctness --
// no RPP oracle needed, unlike every test in tests/. This ported version checks the identical
// property (ported essentially verbatim), ensuring the LabelReader's one-hot encoding and its
// integer-label encoding never disagree on which class a sample belongs to.

#include <gtest/gtest.h>
#include <rpp/rpp.h>  // must precede any framework/ header -- see pipeline_sequence.hpp's file comment

#include <vector>

#include "framework/pipeline_sequence.hpp"
#include "framework/tensor_setup.hpp"

namespace {
using namespace rocaltest;

constexpr unsigned kBatchSize = 4;
constexpr unsigned kNumClasses = kPipelineFixtureNumClasses;

TEST(LabelReaderOneHotTest, OneHotRowMatchesIntegerLabel) {
    const TestConfig cfg{RPP_HOST_BACKEND, Color::RGB,
                        Size{kBatchSize, kPipelineFixtureHeight, kPipelineFixtureWidth}};
    RocalPipeline p(cfg);
    RocalTensor decoded = add_pipeline_reader(p, Color::RGB);
    rocalResize(p.ctx(), decoded, kPipelineFixtureWidth, kPipelineFixtureHeight,
               /*is_output=*/true);
    p.check("rocalResize");
    ASSERT_EQ(rocalVerify(p.ctx()), ROCAL_OK);

    unsigned iterations = 0;
    while (rocalIsEmpty(p.ctx()) == 0) {
        ASSERT_EQ(rocalRun(p.ctx()), 0);
        ++iterations;

        RocalTensorList labels = rocalGetImageLabels(p.ctx());
        ASSERT_NE(labels, nullptr);
        ASSERT_GT(labels->size(), 0u);
        const int* labelBuf = reinterpret_cast<const int*>(labels->at(0)->buffer());

        std::vector<int> oneHot(static_cast<std::size_t>(kBatchSize) * kNumClasses, 0);
        rocalGetOneHotImageLabels(p.ctx(), oneHot.data(), static_cast<int>(kNumClasses),
                                  RocalOutputMemType::ROCAL_MEMCPY_HOST);

        for (unsigned i = 0; i < kBatchSize; ++i) {
            std::vector<unsigned> hotIndices;
            for (unsigned j = 0; j < kNumClasses; ++j)
                if (oneHot[i * kNumClasses + j] != 0) hotIndices.push_back(j);

            ASSERT_EQ(hotIndices.size(), 1u)
                << "sample " << i << " at iteration " << iterations
                << " has a one-hot row naming " << hotIndices.size()
                << " classes instead of exactly 1";
            EXPECT_EQ(static_cast<int>(hotIndices[0]), labelBuf[i])
                << "sample " << i << " at iteration " << iterations
                << ": one-hot column does not match the integer label";
        }
    }
    ASSERT_GT(iterations, 0u) << "pipeline produced no batches at all -- fixture/reader issue";
}

}  // namespace
