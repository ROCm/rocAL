/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// port_21_legacy_ctest_entries plan: ports tests/cpp_api/dataloader_multithread
// (dataloader_multithread_cpu/gpu) into a real, assertion-bearing GTest case.
//
// Legacy dataloader_multithread.cpp spins up one thread per shard, each building its own
// pipeline against rocalJpegFileSourceSingleShard, and only checks every thread's exit status is
// 0. This ported version adds the sharding completeness/no-duplication contract that was always
// implicit but never checked: with N shards processing the same dataset, every sample must be
// seen by exactly one shard -- no sample dropped, none processed twice.
//
// Per the plan's failure-triage protocol (TESTING.md / the plan doc): this assertion's biggest
// risk of a false positive is a bug in the *test's* own collection, not rocAL -- e.g. two shard
// threads racing on a shared container. Each thread here returns its own
// std::vector<SampleRecord> by value through std::future (no shared mutable state between
// threads at all), so a race in this test's own bookkeeping is structurally not possible; any
// mismatch this test finds is therefore attributable to the sharding itself, not a collection
// race.
//
// The "expected full set" to compare shards' union against is derived from an independent,
// unsharded (num_shards=1) reference pass over the same fixture within the same test -- not a
// hardcoded list of expected name strings, which would couple this test to rocAL's internal name-
// formatting convention (full path vs. bare filename, forward vs. platform path separators, ...)
// for no real benefit.

#include <gtest/gtest.h>
#include <rpp/rpp.h>  // must precede any framework/ header -- see pipeline_sequence.hpp's file comment

#include <algorithm>
#include <future>
#include <set>
#include <string>
#include <vector>

#include "framework/config_param.hpp"
#include "framework/pipeline_sequence.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"

namespace {
using namespace rocaltest;

constexpr unsigned kBatchSize = 4;   // divides both 24 (reference) and 12 (each of 2 shards)
constexpr unsigned kNumShards = 2;

std::vector<SampleRecord> RunShard(RppBackend backend, unsigned shardId, unsigned numShards) {
    const TestConfig cfg{backend, Color::RGB,
                        Size{kBatchSize, kPipelineFixtureHeight, kPipelineFixtureWidth}};
    RocalPipeline p(cfg);
    RocalTensor decoded = add_pipeline_reader_single_shard(p, Color::RGB, shardId, numShards);
    rocalResize(p.ctx(), decoded, kPipelineFixtureWidth, kPipelineFixtureHeight,
               /*is_output=*/true);
    p.check("rocalResize");
    if (rocalVerify(p.ctx()) != ROCAL_OK) p.check("rocalVerify");
    return RunSequence(p, kBatchSize);
}

std::vector<SampleRecord> RunReference(RppBackend backend) {
    const TestConfig cfg{backend, Color::RGB,
                        Size{kBatchSize, kPipelineFixtureHeight, kPipelineFixtureWidth}};
    RocalPipeline p(cfg);
    RocalTensor decoded = add_pipeline_reader(p, Color::RGB);
    rocalResize(p.ctx(), decoded, kPipelineFixtureWidth, kPipelineFixtureHeight,
               /*is_output=*/true);
    p.check("rocalResize");
    if (rocalVerify(p.ctx()) != ROCAL_OK) p.check("rocalVerify");
    return RunSequence(p, kBatchSize);
}

class DataloaderMultithreadTest : public SkipListTest<RppBackend> {};

TEST_P(DataloaderMultithreadTest, ShardsPartitionDatasetWithNoOverlap) {
    const RppBackend backend = GetParam();

    // Independent reference pass (num_shards=1): the ground truth this test grades shard
    // completeness against, not a hardcoded name list (see file comment above).
    const std::vector<SampleRecord> reference = RunReference(backend);
    ASSERT_EQ(TotalSamples(reference), kPipelineFixtureTotalImages);
    const std::vector<std::string> referenceNames = AllNames(reference);
    std::set<std::string> expected(referenceNames.begin(), referenceNames.end());
    ASSERT_EQ(expected.size(), referenceNames.size())
        << "reference pass itself produced duplicate names -- fixture or reader issue, not a "
           "sharding issue";

    // N shard threads, each with its own pipeline, its own RocalContext, and its own
    // std::vector<SampleRecord> returned by value -- no shared mutable state (see file comment).
    std::vector<std::future<std::vector<SampleRecord>>> futures;
    for (unsigned shardId = 0; shardId < kNumShards; ++shardId)
        futures.push_back(
            std::async(std::launch::async, RunShard, backend, shardId, kNumShards));

    std::vector<std::vector<std::string>> perShardNames(kNumShards);
    for (unsigned shardId = 0; shardId < kNumShards; ++shardId) {
        std::vector<SampleRecord> seq;
        ASSERT_NO_THROW(seq = futures[shardId].get())
            << "shard " << shardId << " threw while running its pipeline";
        perShardNames[shardId] = AllNames(seq);
    }

    // No overlap: every pair of shards' name sets must be disjoint.
    for (unsigned i = 0; i < kNumShards; ++i) {
        const std::set<std::string> si(perShardNames[i].begin(), perShardNames[i].end());
        for (unsigned j = i + 1; j < kNumShards; ++j) {
            for (const std::string& name : perShardNames[j])
                EXPECT_EQ(si.count(name), 0u)
                    << "sample '" << name << "' was processed by both shard " << i << " and shard "
                    << j;
        }
    }

    // Completeness: the union of every shard's names must equal the reference set exactly (no
    // sample dropped by sharding).
    std::vector<std::string> allShardNames;
    for (const auto& names : perShardNames)
        allShardNames.insert(allShardNames.end(), names.begin(), names.end());
    const std::set<std::string> actualUnion(allShardNames.begin(), allShardNames.end());
    EXPECT_EQ(actualUnion, expected);
    EXPECT_EQ(allShardNames.size(), expected.size())
        << "total samples across shards does not match the dataset size -- either a drop or a "
           "duplicate within a single shard";
}

INSTANTIATE_TEST_SUITE_P(Pipeline, DataloaderMultithreadTest,
                         ::testing::ValuesIn(available_backends()),
                         [](const ::testing::TestParamInfo<RppBackend>& info) {
                             return backend_name(info.param);
                         });

}  // namespace
