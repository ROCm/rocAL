/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// port_21_legacy_ctest_entries plan: shared machinery for the pipeline-lifecycle ports
// (basic_test, dataloader_multithread, serialization_test, checkpoint_test/
// restore_checkpoint_test). Unlike every op test in tests/ (one rocalRun() call, one batch,
// compared pixel-for-pixel against an RPP oracle), these exercise multi-iteration pipeline
// behavior -- epoch counts, sharding completeness, serialize/restore identity -- so they need a
// loop that drives rocalRun() repeatedly and collects per-iteration (names, labels, pixels)
// instead of tensor_setup.hpp's single-shot RunOp/DecodeFixture.
//
// Reuses tensor_setup.hpp's RocalPipeline (RAII context) and HostTensor/read_output directly --
// both are already generic over batch size/backend via TestConfig, nothing pipeline-lifecycle-
// specific needed duplicating there. What's new here is: a reader pointed at the separate
// multi-class pipeline fixture (CMakeLists.txt's ROCAL_CPP_TEST_PIPELINE_FIXTURE_DIR, not the
// op-suite's single-class one), name/label readback, and the run-to-completion-or-N-iterations
// loop itself.

#ifndef ROCAL_TEST_PIPELINE_SEQUENCE_H
#define ROCAL_TEST_PIPELINE_SEQUENCE_H

// Every rocal_api_*.h declaration this header needs (rocalJpegFileSourceSingleShard,
// rocalIsEmpty, rocalGetImageNameLen/rocalGetImageLabels, ...) already comes in transitively via
// tensor_setup.hpp below -- no direct rocal_api*.h include needed here. Importantly, do NOT add
// one: every .cpp in tests/ that uses these framework headers includes <rpp/rpp.h> as its very
// first substantive include, before any "framework/..." header, specifically so rpp.h's HIP
// fp16 typedef (hip/hip_fp16.h's `using half = __half;`) is established before
// tensor_setup.hpp's own rocal_api_types.h runs its `using half_float::half;` -- the reverse
// order is a hard redefinition error. Including a rocal_api*.h header directly from this file
// would risk reintroducing that ordering problem for any .cpp that includes this header without
// itself having already pulled in rpp.h first.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "config_param.hpp"
#include "tensor_setup.hpp"

namespace rocaltest {

// RAII around a RocalContext this test code did not itself create via rocalCreate -- the
// serialization_test and checkpoint ports both need this: rocalDeserialize and (for checkpoint's
// third, "freshly restored" handle) rocalCreate-then-rocalRestoreFromSerializedCheckpoint both
// hand back/populate a RocalContext that still needs rocalRelease on scope exit, but
// tensor_setup.hpp's RocalPipeline unconditionally calls rocalCreate itself in its constructor,
// so it can't wrap an already-obtained context. Same check()-on-non-OK-status convention as
// RocalPipeline, for consistent error messages across both.
class OwnedContext {
   public:
    explicit OwnedContext(RocalContext ctx) : ctx_(ctx) {}
    ~OwnedContext() {
        if (ctx_ != nullptr) rocalRelease(ctx_);
    }
    OwnedContext(const OwnedContext&) = delete;
    OwnedContext& operator=(const OwnedContext&) = delete;

    // Move-only (not just non-copyable): BuildCheckpointGraph (checkpoint_restore_test.cpp)
    // constructs one of these and returns it by value.
    OwnedContext(OwnedContext&& other) noexcept : ctx_(other.ctx_) { other.ctx_ = nullptr; }
    OwnedContext& operator=(OwnedContext&& other) noexcept {
        if (this != &other) {
            if (ctx_ != nullptr) rocalRelease(ctx_);
            ctx_ = other.ctx_;
            other.ctx_ = nullptr;
        }
        return *this;
    }

    RocalContext ctx() const { return ctx_; }

    void check(const char* step) const {
        if (ctx_ == nullptr) throw std::runtime_error(std::string(step) + ": null context");
        if (rocalGetStatus(ctx_) != ROCAL_OK)
            throw std::runtime_error(std::string(step) + ": " + rocalGetErrorMessage(ctx_));
    }

   private:
    RocalContext ctx_;
};

inline constexpr unsigned kPipelineFixtureWidth = ROCAL_CPP_TEST_PIPELINE_FIXTURE_WIDTH;
inline constexpr unsigned kPipelineFixtureHeight = ROCAL_CPP_TEST_PIPELINE_FIXTURE_HEIGHT;
inline constexpr unsigned kPipelineFixtureNumClasses = ROCAL_CPP_TEST_PIPELINE_FIXTURE_NUM_CLASSES;
inline constexpr unsigned kPipelineFixtureImagesPerClass =
    ROCAL_CPP_TEST_PIPELINE_FIXTURE_IMAGES_PER_CLASS;
inline constexpr unsigned kPipelineFixtureTotalImages = ROCAL_CPP_TEST_PIPELINE_FIXTURE_TOTAL_IMAGES;

inline const char* pipeline_fixture_dir() { return ROCAL_CPP_TEST_PIPELINE_FIXTURE_DIR; }

// One batch's worth of readback from a single rocalRun() call.
struct SampleRecord {
    std::vector<std::string> names;
    std::vector<int> labels;
    // Flattened NHWC/NCHW batch output, as read back by tensor_setup.hpp's read_output -- empty
    // unless the caller asked RunSequence to collect pixels (basic_test/dataloader_multithread's
    // shape/count/sharding assertions don't need pixels at all; only serialization_test's and
    // checkpoint's identity assertions do).
    std::vector<std::uint8_t> pixels;
};

// Adds the common reader stage for the pipeline-lifecycle ports: same multi-class fixture
// directory for all of them, decode size pinned to the fixture's own generated size (so there is
// nothing to up/downscale, same rationale as tensor_setup.hpp's add_reader), shuffle/loop left
// as explicit parameters since dataloader_multithread and basic_test each want different values
// (legacy basic_test.cpp never shuffles; dataloader_multithread.cpp takes shuffle as a CLI arg).
inline RocalTensor add_pipeline_reader(const RocalPipeline& p, Color color, bool shuffle = false,
                                       bool loop = false,
                                       RocalDecoderType decoder = RocalDecoderType::ROCAL_DECODER_TJPEG,
                                       unsigned decodeWidth = kPipelineFixtureWidth,
                                       unsigned decodeHeight = kPipelineFixtureHeight) {
    const char* path = pipeline_fixture_dir();
    rocalCreateLabelReader(p.ctx(), path);
    p.check("rocalCreateLabelReader");
    RocalTensor decoded = rocalJpegFileSource(
        p.ctx(), path, color_format(color), /*internal_shard_count=*/1, /*is_output=*/false,
        shuffle, loop, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, decodeWidth, decodeHeight, decoder);
    p.check("rocalJpegFileSource");
    return decoded;
}

// Single-shard counterpart of add_pipeline_reader, for dataloader_multithread's port: each
// thread builds its own pipeline against one shard of the same fixture directory.
inline RocalTensor add_pipeline_reader_single_shard(const RocalPipeline& p, Color color,
                                                    unsigned shard_id, unsigned num_shards,
                                                    bool shuffle = false) {
    const char* path = pipeline_fixture_dir();
    rocalCreateLabelReader(p.ctx(), path);
    p.check("rocalCreateLabelReader");
    RocalTensor decoded = rocalJpegFileSourceSingleShard(
        p.ctx(), path, color_format(color), shard_id, num_shards, /*is_output=*/false, shuffle,
        /*loop=*/false, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, kPipelineFixtureWidth,
        kPipelineFixtureHeight);
    p.check("rocalJpegFileSourceSingleShard");
    return decoded;
}

// Reads the current batch's image names + integer labels off the context, in the same
// length-prefixed-concatenated-string shape every legacy sample program (basic_test.cpp,
// dataloader_multithread.cpp, serialization_test.cpp, checkpoint_test.cpp) unpacks by hand.
inline void ReadNamesAndLabels(RocalContext ctx, unsigned batchSize, std::vector<std::string>& names,
                               std::vector<int>& labels) {
    std::vector<int> nameLens(batchSize);
    const unsigned totalLen = rocalGetImageNameLen(ctx, nameLens.data());
    std::vector<char> buf(static_cast<std::size_t>(totalLen) + 1, '\0');
    rocalGetImageName(ctx, buf.data());
    const std::string all(buf.data(), totalLen);

    names.assign(batchSize, std::string());
    std::size_t pos = 0;
    for (unsigned i = 0; i < batchSize; ++i) {
        const std::size_t len = static_cast<std::size_t>(nameLens[i]);
        names[i] = all.substr(pos, len);
        pos += len;
    }

    RocalTensorList labelList = rocalGetImageLabels(ctx);
    if (labelList == nullptr || labelList->size() == 0)
        throw std::runtime_error("ReadNamesAndLabels: rocalGetImageLabels returned no labels");
    const int* labelBuf = reinterpret_cast<const int*>(labelList->at(0)->buffer());
    labels.assign(labelBuf, labelBuf + batchSize);
}

// Drives an already-built-and-verified pipeline (reader [+ op] already added, rocalVerify
// already called) through rocalRun() until rocalIsEmpty() or `maxIterations` batches have run
// (maxIterations < 0 means "run to completion"), collecting one SampleRecord per iteration.
// `collectPixels` controls whether each record's actual output buffer is read back
// (tensor_setup.hpp's read_output) -- skip this for ports that only need names/labels/counts, to
// avoid needless host copies.
inline std::vector<SampleRecord> RunSequence(RocalContext ctx, unsigned batchSize,
                                             int maxIterations = -1, bool collectPixels = false) {
    std::vector<SampleRecord> out;
    int iter = 0;
    while (rocalIsEmpty(ctx) == 0 && (maxIterations < 0 || iter < maxIterations)) {
        if (rocalRun(ctx) != 0) {
            if (rocalGetStatus(ctx) != ROCAL_OK)
                throw std::runtime_error(std::string("rocalRun: ") + rocalGetErrorMessage(ctx));
            throw std::runtime_error("rocalRun: failed with no error message");
        }

        SampleRecord rec;
        ReadNamesAndLabels(ctx, batchSize, rec.names, rec.labels);
        if (collectPixels) {
            const HostTensor t = read_output(ctx);
            rec.pixels = t.data;
        }
        out.push_back(std::move(rec));
        ++iter;
    }
    return out;
}

// RocalPipeline-handle convenience overload (every other port in this file uses this one; the
// raw-RocalContext overload above exists for serialization_test/checkpoint's second/third
// contexts -- see OwnedContext's comment above).
inline std::vector<SampleRecord> RunSequence(const RocalPipeline& p, unsigned batchSize,
                                             int maxIterations = -1, bool collectPixels = false) {
    return RunSequence(p.ctx(), batchSize, maxIterations, collectPixels);
}

// Flattens a sequence's per-iteration names into one ordered list, e.g. for comparing two
// sequences' full sample order, or collecting a shard's processed-name set.
inline std::vector<std::string> AllNames(const std::vector<SampleRecord>& seq) {
    std::vector<std::string> names;
    for (const auto& rec : seq)
        names.insert(names.end(), rec.names.begin(), rec.names.end());
    return names;
}

inline std::size_t TotalSamples(const std::vector<SampleRecord>& seq) {
    std::size_t total = 0;
    for (const auto& rec : seq) total += rec.names.size();
    return total;
}

}  // namespace rocaltest

#endif  // ROCAL_TEST_PIPELINE_SEQUENCE_H
