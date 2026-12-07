/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// port_21_legacy_ctest_entries plan: ports tests/cpp_api/checkpoint_test +
// restore_checkpoint_test (CTest entries checkpoint_save/checkpoint_restore) into one in-process
// GTest case, per the confirmed plan design.
//
// Legacy checkpoint_test.cpp/restore_checkpoint_test.cpp are two separate OS processes that hand
// off a "checkpoint.bin" file on disk: the first process runs 15 iterations, checkpoints, keeps
// running to completion, and writes the checkpoint bytes to a file; the second process (a
// completely separate binary invocation, no shared memory or object identity with the first)
// reads that file and restores a brand-new pipeline handle from it. Neither process checks
// anything beyond exit code 0 -- restoring from the wrong sample, or silently restarting from the
// beginning, would still pass.
//
// Folded into one process here because rocalGetSerializedCheckpointString/
// rocalRestoreFromSerializedCheckpoint already operate on an in-memory byte string -- writing
// that string to a file and reading it back is exercising std::ofstream/ifstream, not rocAL's
// checkpoint logic. The actual contract under test -- can a pipeline handle with zero execution
// history of its own correctly resume exactly where a different, no-longer-running handle left
// off, using nothing but the serialized bytes -- is preserved exactly: `live` below is driven to
// iteration 15 and then never run again (standing in for "the process that crashed"), and
// `restored` is a third, entirely separate rocalCreate() handle, never driven through iterations
// 1-15 itself, that must reconstruct "I'm actually at sample 16" purely from the byte buffer.
//
// `reference` (run straight through, uninterrupted) exists purely to provide ground truth: there
// is no uninterrupted twin of `live` to compare `restored` against otherwise.

#include <gtest/gtest.h>
#include <rpp/rpp.h>  // must precede any framework/ header -- see pipeline_sequence.hpp's file comment

#include <string>
#include <vector>

#include "framework/pipeline_sequence.hpp"
#include "framework/seeded_random.hpp"
#include "framework/tensor_setup.hpp"

namespace {
using namespace rocaltest;

constexpr unsigned kBatchSize = 1;  // matches legacy checkpoint_test.cpp's inputBatchSize
constexpr int kCheckpointIterations = 15;  // matches legacy's CHECKPOINT_ITERATIONS
static_assert(kCheckpointIterations < kPipelineFixtureTotalImages,
             "the checkpoint must land before the dataset is exhausted, leaving a real tail to "
             "verify the restored pipeline against");

// Builds the one graph shape this whole test uses: reader -> rocalBrightness(is_output=true),
// matching legacy checkpoint_test.cpp's own augmentation exactly. Returns an unverified,
// just-built OwnedContext -- callers call rocalVerify() themselves (checkpoint restore requires
// verify-but-not-yet-run, per rocalRestoreFromSerializedCheckpoint's documented precondition).
OwnedContext BuildCheckpointGraph(bool enableCheckpointing) {
    RocalContext raw =
        rocalCreate(kBatchSize, ROCAL_PROCESS_CPU, /*gpu_id=*/0, /*cpu_thread_count=*/1,
                   /*prefetch_queue_depth=*/2, ROCAL_UINT8, enableCheckpointing);
    if (raw == nullptr) throw std::runtime_error("rocalCreate failed");
    OwnedContext ctx(raw);
    rocalSetSeed(kSeed);

    rocalCreateLabelReader(ctx.ctx(), pipeline_fixture_dir());
    ctx.check("rocalCreateLabelReader");
    RocalTensor decoded = rocalJpegFileSource(
        ctx.ctx(), pipeline_fixture_dir(), ROCAL_COLOR_RGB24, /*internal_shard_count=*/1,
        /*is_output=*/false, /*shuffle=*/false, /*loop=*/false,
        ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, kPipelineFixtureWidth, kPipelineFixtureHeight);
    ctx.check("rocalJpegFileSource");
    rocalBrightness(ctx.ctx(), decoded, /*is_output=*/true);
    ctx.check("rocalBrightness");
    return ctx;
}

void AssertValidRecord(const SampleRecord& rec) {
    ASSERT_EQ(rec.names.size(), kBatchSize);
    ASSERT_EQ(rec.labels.size(), kBatchSize);
    EXPECT_FALSE(rec.names[0].empty());
    EXPECT_GE(rec.labels[0], 0);
}

TEST(CheckpointRestoreTest, RestoredPipelineContinuesFromCheckpointedPoint) {
    // Step 1: reference pipeline, run straight through, uninterrupted -- ground truth.
    OwnedContext reference = BuildCheckpointGraph(/*enableCheckpointing=*/false);
    ASSERT_EQ(rocalVerify(reference.ctx()), ROCAL_OK);
    const std::vector<SampleRecord> referenceSeq = RunSequence(reference.ctx(), kBatchSize);
    ASSERT_EQ(TotalSamples(referenceSeq), kPipelineFixtureTotalImages);

    // Step 2: `live` -- stands in for "the process about to crash". Run to iteration 15,
    // checkpoint to an in-memory byte string, then deliberately never run it again.
    OwnedContext live = BuildCheckpointGraph(/*enableCheckpointing=*/true);
    ASSERT_EQ(rocalVerify(live.ctx()), ROCAL_OK);
    const std::vector<SampleRecord> firstPhase =
        RunSequence(live.ctx(), kBatchSize, kCheckpointIterations);
    ASSERT_EQ(TotalSamples(firstPhase), static_cast<std::size_t>(kCheckpointIterations));
    for (const SampleRecord& rec : firstPhase) AssertValidRecord(rec);

    size_t checkpointSize = 0;
    ASSERT_EQ(rocalCheckpoint(live.ctx(), &checkpointSize), ROCAL_OK);
    ASSERT_GT(checkpointSize, 0u);
    std::string checkpointBytes(checkpointSize, '\0');
    ASSERT_EQ(rocalGetSerializedCheckpointString(live.ctx(), checkpointBytes.data()), ROCAL_OK);

    // Addendum the confirmed design keeps from the legacy test: taking a checkpoint must not
    // disturb the live pipeline -- it should keep producing valid output afterward.
    const std::vector<SampleRecord> liveContinuation =
        RunSequence(live.ctx(), kBatchSize, /*maxIterations=*/3);
    ASSERT_EQ(liveContinuation.size(), 3u);
    for (const SampleRecord& rec : liveContinuation) AssertValidRecord(rec);

    // Step 3: `restored` -- stands in for "a new process after the crash/restart". A third,
    // completely separate rocalCreate() handle, never driven through iterations 1-15 (or
    // live's extra 3) itself, restored purely from the byte string.
    OwnedContext restored = BuildCheckpointGraph(/*enableCheckpointing=*/true);
    ASSERT_EQ(rocalVerify(restored.ctx()), ROCAL_OK);
    ASSERT_EQ(rocalRestoreFromSerializedCheckpoint(restored.ctx(), checkpointBytes.data(),
                                                   checkpointSize),
             ROCAL_OK);

    // Step 4: run restored to completion; its sequence must exactly match reference's tail
    // starting right after the checkpointed sample (index kCheckpointIterations).
    const std::vector<SampleRecord> restoredSeq = RunSequence(restored.ctx(), kBatchSize);
    const std::size_t expectedTail = kPipelineFixtureTotalImages - kCheckpointIterations;
    ASSERT_EQ(TotalSamples(restoredSeq), expectedTail);
    for (const SampleRecord& rec : restoredSeq) AssertValidRecord(rec);

    ASSERT_EQ(referenceSeq.size(), kPipelineFixtureTotalImages);
    std::vector<std::string> expectedTailNames, actualTailNames;
    std::vector<int> expectedTailLabels, actualTailLabels;
    for (std::size_t i = kCheckpointIterations; i < referenceSeq.size(); ++i) {
        expectedTailNames.insert(expectedTailNames.end(), referenceSeq[i].names.begin(),
                                 referenceSeq[i].names.end());
        expectedTailLabels.insert(expectedTailLabels.end(), referenceSeq[i].labels.begin(),
                                  referenceSeq[i].labels.end());
    }
    for (const SampleRecord& rec : restoredSeq) {
        actualTailNames.insert(actualTailNames.end(), rec.names.begin(), rec.names.end());
        actualTailLabels.insert(actualTailLabels.end(), rec.labels.begin(), rec.labels.end());
    }
    EXPECT_EQ(actualTailNames, expectedTailNames)
        << "restored pipeline did not resume at the correct sample";
    EXPECT_EQ(actualTailLabels, expectedTailLabels);
}

}  // namespace
