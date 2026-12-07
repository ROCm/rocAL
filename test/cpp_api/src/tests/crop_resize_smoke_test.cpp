/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// port_21_legacy_ctest_entries plan: ports the legacy CTest entries unit_tests_cpu/gpu/gray
// (unit_tests.cpp test_case=1, plain rocalCropResize) into a smoke-tier GTest case.
//
// Per TESTING.md's deferred-ops note, `CropResize` (case 1, rocalCropResize) is excluded from
// tests/'s op-vs-RPP-oracle suite: its random crop area is not seed-replicable the way Option A
// needs (same reason SSDRandomCrop/RandomResizedCrop are excluded), so `CropResizeFixed`
// (case 30) is ported there in its place as the oracle-comparable surrogate. This test stays
// consistent with that exclusion rather than re-litigating it: it checks the same shape/count/
// label sanity properties basic_pipeline_test.cpp checks for the ops it does cover, with no
// pixel-oracle comparison attempted here either -- it would need the same un-replicable random
// draw CropResizeTest.cpp would have needed, which is exactly why that test doesn't exist.

#include <gtest/gtest.h>
#include <rpp/rpp.h>  // must precede any framework/ header -- see pipeline_sequence.hpp's file comment

#include <string>
#include <vector>

#include "framework/config_param.hpp"
#include "framework/pipeline_sequence.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"

namespace {
using namespace rocaltest;

constexpr unsigned kBatchSize = 4;
constexpr unsigned kResizeW = 32, kResizeH = 24;

struct CropResizeParams {
    RppBackend backend;
    Color color;

    std::string name() const { return backend_name(backend) + "_" + color_name(color); }
};

class CropResizeSmokeTest : public SkipListTest<CropResizeParams> {};

TEST_P(CropResizeSmokeTest, FullEpochProducesValidOutput) {
    const CropResizeParams params = GetParam();
    const TestConfig cfg{params.backend, params.color,
                        Size{kBatchSize, kPipelineFixtureHeight, kPipelineFixtureWidth}};
    RocalPipeline p(cfg);
    RocalTensor decoded = add_pipeline_reader(p, params.color);
    // No explicit area/aspect_ratio/drift FloatParams, matching legacy unit_tests.cpp's
    // test_case==1 call exactly (rocalCropResize(handle, input, resize_w, resize_h, true)) --
    // the random crop area this draws is the very thing that makes it un-replicable for a pixel
    // oracle (see file comment above), so this test deliberately does not pin it.
    rocalCropResize(p.ctx(), decoded, kResizeW, kResizeH, /*is_output=*/true);
    p.check("rocalCropResize");
    ASSERT_EQ(rocalVerify(p.ctx()), ROCAL_OK);

    const std::vector<SampleRecord> epoch =
        RunSequence(p, kBatchSize, /*maxIterations=*/-1, /*collectPixels=*/true);
    ASSERT_EQ(TotalSamples(epoch), kPipelineFixtureTotalImages);

    const unsigned channels = channels_of(params.color);
    for (const SampleRecord& rec : epoch) {
        ASSERT_EQ(rec.names.size(), kBatchSize);
        ASSERT_EQ(rec.labels.size(), kBatchSize);
        for (const std::string& name : rec.names) EXPECT_FALSE(name.empty());
        for (int label : rec.labels) {
            EXPECT_GE(label, 0);
            EXPECT_LT(label, static_cast<int>(kPipelineFixtureNumClasses));
        }
        EXPECT_EQ(rec.pixels.size(),
                 static_cast<std::size_t>(kBatchSize) * kResizeH * kResizeW * channels);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Pipeline, CropResizeSmokeTest,
    ::testing::ValuesIn([] {
        std::vector<CropResizeParams> params;
        for (RppBackend backend : available_backends())
            for (Color color : {Color::RGB, Color::Gray}) params.push_back({backend, color});
        return params;
    }()),
    [](const ::testing::TestParamInfo<CropResizeParams>& info) { return info.param.name(); });

}  // namespace
