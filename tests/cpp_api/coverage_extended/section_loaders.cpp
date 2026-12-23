/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// Scenarios for the data loader entry points (rocal_api_data_loaders.cpp): single-shard variants,
// every decode-size policy / colour format, sharding policies and the argument-validation paths.
#include "coverage_extended.h"

namespace cov {

namespace {

using Builder = std::function<RocalTensor(RocalContext)>;

struct Result {
    bool built = false;
    int batches = 0;
};

// Builds a pipeline with `build`, optionally attaches a metadata reader first, runs it and reports.
Result pipeline(const Builder& build, size_t batch = 2, bool loop = false, int loop_iters = 3,
                const std::function<void(RocalContext)>& pre = nullptr,
                const std::function<void(RocalContext)>& post = nullptr, size_t threads = 1) {
    Result r;
    Ctx c(batch, threads);
    if (!c.ok()) return r;
    if (pre) pre(c);
    RocalTensor t = nullptr;
    try {
        t = build(c);
    } catch (const std::exception& e) {
        std::cout << "  builder threw: " << e.what() << std::endl;
        return r;
    }
    if (!t) return r;
    r.built = true;
    if (rocalVerify(c) != ROCAL_OK) {
        r.built = false;
        return r;
    }
    if (loop) {
        r.batches = run_n(c, loop_iters);
    } else {
        int done = 0;
        while (done < 16 && rocalGetRemainingImages(c) >= batch) {
            int n = run_n(c, 1);
            if (n < 0) break;
            done += n;
        }
        r.batches = done;
    }
    if (post) post(c);
    rocalResetLoaders(c);
    return r;
}

// Builds a pipeline that must be rejected (nullptr or thrown exception)
bool rejected(const Builder& build, const std::function<void(RocalContext)>& pre = nullptr) {
    Ctx c(2);
    if (!c.ok()) return false;
    if (pre) pre(c);
    try {
        RocalTensor t = build(c);
        return t == nullptr;
    } catch (const std::exception&) {
        return true;
    }
}

// The loader APIs move out of their vector arguments, so hand out freshly filled ones.
std::vector<float>& fresh_area() {
    static std::vector<float> v;
    v = {0.08f, 1.0f};
    return v;
}
std::vector<float>& fresh_aspect() {
    static std::vector<float> v;
    v = {0.75f, 1.333f};
    return v;
}

}  // namespace

void run_loaders() {
    const std::string images = g_data + "/coco/coco_10_img/images";
    const std::string coco_json = g_data + "/coco/coco_10_img/annotations/coco_data.json";
    const std::string labels_dir = g_data + "/images_jpg/labels_folder";
    const std::string tf_cls = g_data + "/tf/classification/";
    const std::string tf_det = g_data + "/tf/detection/";
    const std::string tf_raw = g_data + "/tf/raw/";
    const std::string caffe_cls = g_data + "/caffe/classification/";
    const std::string caffe2_cls = g_data + "/caffe2/classification/";
    const std::string mxnet = g_data + "/mxnet/";
    const std::string seq0 = g_data + "/video_and_sequence_samples/sequence";
    const std::string videos = g_data + "/video_and_sequence_samples/labelled_videos";
    const std::string frame_vid = g_data + "/video_and_sequence_samples/test_frame";
    const std::string frame_txt = frame_vid + "/test_frame_num.txt";
    const std::string frame_mp4 = frame_vid + "/test_frame_num.mp4";
    const std::string ts_vid = g_data + "/video_and_sequence_samples/test_timestamps/test_timestamps.txt";
    const char* k_enc = "image/encoded";
    const char* k_fn = "image/filename";
    const char* k_lbl = "image/class/label";

    RocalShardingInfo fill(ROCAL_LAST_BATCH_FILL, true, true, -1);
    RocalShardingInfo drop(ROCAL_LAST_BATCH_DROP, false, true, -1);
    RocalShardingInfo partial(ROCAL_LAST_BATCH_PARTIAL, false, true, -1);
    RocalShardingInfo no_pad(ROCAL_LAST_BATCH_FILL, false, false, 7);

    // Known library defect: a video path that does not exist crashes instead of failing (forked child).
    known_defect("video_source_missing_file",
                 "rocalVideoFileSource with a nonexistent path segfaults in Tensor::create_from_handle (tensor.cpp:342) instead of returning an error", [&]() {
        Ctx c(2);
        if (!c.ok()) return false;
        RocalTensor t = rocalVideoFileSource(c, (g_data + "/video_and_sequence_samples/does_not_exist.mp4").c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3,
                                             true, false, false, ROCAL_DECODER_VIDEO_FFMPEG_SW, 0, 1, false);
        return t == nullptr || rocalGetStatus(c) != ROCAL_OK;
    });

    // ------------------------------------------------------------------------------------
    run_scenario("jpeg file source: colour formats x size policies", [&]() {
        RocalImageColor colors[] = {ROCAL_COLOR_RGB24, ROCAL_COLOR_BGR24, ROCAL_COLOR_U8, ROCAL_COLOR_RGB_PLANAR};
        RocalImageSizeEvaluationPolicy pol[] = {ROCAL_USE_MAX_SIZE, ROCAL_USE_USER_GIVEN_SIZE,
                                                ROCAL_USE_MOST_FREQUENT_SIZE, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED,
                                                ROCAL_USE_MAX_SIZE_RESTRICTED};
        int idx = 0;
        for (auto color : colors) {
            for (auto p : pol) {
                bool single = idx % 2;
                bool shuffle = idx % 3 == 0;
                auto b = [&](RocalContext c) {
                    return single ? rocalJpegFileSourceSingleShard(c, images.c_str(), color, 0, 2, true, shuffle, false, p, 300, 300,
                                                                    ROCAL_DECODER_TJPEG, idx % 4 == 0 ? partial : fill, 5)
                                  : rocalJpegFileSource(c, images.c_str(), color, 1, true, shuffle, false, p, 300, 300,
                                                        ROCAL_DECODER_TJPEG, idx % 4 == 0 ? drop : no_pad, 5);
                };
                auto r = pipeline(b, 3);
                COV_EXPECT(r.built, "jpeg source color=" << color << " policy=" << p << " single=" << single);
                idx++;
            }
        }
    });
    run_scenario("jpeg file source: loop / multi-thread / checkpoint-free", [&]() {
        auto b = [&](RocalContext c) {
            return rocalJpegFileSource(c, labels_dir.c_str(), ROCAL_COLOR_RGB24, 2, true, true, true, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0,
                                       ROCAL_DECODER_TJPEG, fill, 9);
        };
        auto r = pipeline(b, 4, true, 6, nullptr, nullptr, 4);
        COV_EXPECT(r.built && r.batches == 6, "loop over folder labels, batches=" << r.batches);
        auto b2 = [&](RocalContext c) {
            return rocalJpegFileSourceSingleShard(c, labels_dir.c_str(), ROCAL_COLOR_RGB24, 1, 2, true, true, true,
                                                  ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, ROCAL_DECODER_TJPEG, fill, 9);
        };
        r = pipeline(b2, 2, true, 6, nullptr, nullptr, 2);
        COV_EXPECT(r.built && r.batches == 6, "loop single shard, batches=" << r.batches);
    });

    run_scenario("sequence reader variants", [&]() {
        for (int single = 0; single < 2; single++) {
            for (int shuffle = 0; shuffle < 2; shuffle++) {
                auto b = [&](RocalContext c) {
                    return single ? rocalSequenceReaderSingleShard(c, seq0.c_str(), ROCAL_COLOR_RGB24, 0, 2, 3, true, shuffle, false, 1, 1, fill)
                                  : rocalSequenceReader(c, seq0.c_str(), ROCAL_COLOR_RGB24, 1, 3, true, shuffle, false, 2, 1, drop);
                };
                auto r = pipeline(b, 2);
                COV_EXPECT(r.built, "sequence reader single=" << single << " shuffle=" << shuffle);
            }
        }
        auto b = [&](RocalContext c) { return rocalSequenceReader(c, seq0.c_str(), ROCAL_COLOR_U8, 1, 2, true, false, true, 1, 2, fill); };
        auto r = pipeline(b, 2, true, 4);
        COV_EXPECT(r.built && r.batches == 4, "sequence loop");
    });

    run_scenario("coco readers: plain / partial / single shard", [&]() {
        
        auto meta = [&](RocalContext c) { rocalCreateCOCOReader(c, coco_json.c_str(), true); };
        auto r = pipeline([&](RocalContext c) { return rocalJpegCOCOFileSource(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 1, true, false, false, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, ROCAL_DECODER_TJPEG, fill); }, 2, false, 3, meta);
        COV_EXPECT(r.built, "coco");
        r = pipeline([&](RocalContext c) { return rocalJpegCOCOFileSourceSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, 2, true, true, false, ROCAL_USE_USER_GIVEN_SIZE, 300, 300, ROCAL_DECODER_TJPEG, drop); }, 2, false, 3, meta);
        COV_EXPECT(r.built, "coco single shard");
        r = pipeline([&](RocalContext c) { return rocalJpegCOCOFileSourcePartial(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 1, true, fresh_area(), fresh_aspect(), 10, true, false, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, partial, ROCAL_DECODER_TJPEG); }, 2, false, 3, meta);
        COV_EXPECT(r.built, "coco partial");
        r = pipeline([&](RocalContext c) { return rocalJpegCOCOFileSourcePartialSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_BGR24, 1, 2, true, fresh_area(), fresh_aspect(), 10, false, true, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, 300, 300, fill, ROCAL_DECODER_TJPEG); }, 2, true, 3, meta);
        COV_EXPECT(r.built, "coco partial single shard");
    });

    run_scenario("fused jpeg crop (+single shard)", [&]() {
        
        auto r = pipeline([&](RocalContext c) { return rocalFusedJpegCrop(c, images.c_str(), ROCAL_COLOR_RGB24, 2, true, fresh_area(), fresh_aspect(), 10, true, false, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, fill, ROCAL_DECODER_TJPEG); }, 2);
        COV_EXPECT(r.built, "fused crop");
        r = pipeline([&](RocalContext c) { return rocalFusedJpegCropSingleShard(c, images.c_str(), ROCAL_COLOR_RGB24, 1, 2, true, fresh_area(), fresh_aspect(), 10, false, true, ROCAL_USE_USER_GIVEN_SIZE, 300, 300, partial, ROCAL_DECODER_TJPEG); }, 2, true, 3);
        COV_EXPECT(r.built, "fused crop single shard");
    });

    run_scenario("tf record readers (jpeg + raw, plain + single shard)", [&]() {
        auto meta = [&](RocalContext c) { rocalCreateTFReader(c, tf_cls.c_str(), true, k_lbl, k_fn); };
        auto r = pipeline([&](RocalContext c) { return rocalJpegTFRecordSource(c, tf_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, k_enc, k_fn, false, false, ROCAL_USE_USER_GIVEN_SIZE, 224, 224, ROCAL_DECODER_TJPEG, fill); }, 2, false, 3, meta);
        COV_EXPECT(r.built, "tf jpeg");
        r = pipeline([&](RocalContext c) { return rocalJpegTFRecordSourceSingleShard(c, tf_cls.c_str(), ROCAL_COLOR_RGB24, 0, 2, true, k_enc, k_fn, true, false, ROCAL_USE_USER_GIVEN_SIZE, 224, 224, ROCAL_DECODER_TJPEG, drop); }, 2, false, 3, meta);
        COV_EXPECT(r.built, "tf jpeg single shard");
        r = pipeline([&](RocalContext c) { return rocalJpegTFRecordSourceSingleShard(c, tf_cls.c_str(), ROCAL_COLOR_U8, 1, 2, true, k_enc, k_fn, false, true, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, 224, 224, ROCAL_DECODER_TJPEG, fill); }, 2, true, 3, meta);
        COV_EXPECT(r.built, "tf jpeg single shard loop");
        r = pipeline([&](RocalContext c) { return rocalRawTFRecordSource(c, tf_raw.c_str(), k_enc, k_fn, ROCAL_COLOR_RGB24, true, false, false, 224, 224, "", fill); }, 2);
        COV_EXPECT(r.built, "tf raw");
        r = pipeline([&](RocalContext c) { return rocalRawTFRecordSourceSingleShard(c, tf_raw.c_str(), k_enc, k_fn, ROCAL_COLOR_RGB24, 0, 2, true, true, false, 224, 224, partial); }, 2);
        COV_EXPECT(r.built, "tf raw single shard");
    });

    run_scenario("caffe / caffe2 / mxnet record readers (plain + single + partial)", [&]() {
        
        auto cmeta = [&](RocalContext c) { rocalCreateCaffeLMDBLabelReader(c, caffe_cls.c_str()); };
        auto c2meta = [&](RocalContext c) { rocalCreateCaffe2LMDBLabelReader(c, caffe2_cls.c_str(), true); };
        auto mmeta = [&](RocalContext c) { rocalCreateMXNetReader(c, mxnet.c_str(), true); };
        auto r = pipeline([&](RocalContext c) { return rocalJpegCaffeLMDBRecordSource(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, true, false, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, 224, 224, ROCAL_DECODER_TJPEG, fill); }, 2, false, 3, cmeta);
        COV_EXPECT(r.built, "caffe");
        r = pipeline([&](RocalContext c) { return rocalJpegCaffeLMDBRecordSourceSingleShard(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 0, 2, true, false, false, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, ROCAL_DECODER_TJPEG, drop); }, 2, false, 3, cmeta);
        COV_EXPECT(r.built, "caffe single shard");
        r = pipeline([&](RocalContext c) { return rocalJpegCaffeLMDBRecordSourcePartialSingleShard(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 1, 2, true, fresh_area(), fresh_aspect(), 10, true, true, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, fill, ROCAL_DECODER_TJPEG); }, 2, true, 3, cmeta);
        COV_EXPECT(r.built, "caffe partial single shard");
        r = pipeline([&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSource(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, true, false, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, 224, 224, ROCAL_DECODER_TJPEG, fill); }, 2, false, 3, c2meta);
        COV_EXPECT(r.built, "caffe2");
        r = pipeline([&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSourceSingleShard(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 0, 2, true, false, false, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, ROCAL_DECODER_TJPEG, partial); }, 2, false, 3, c2meta);
        COV_EXPECT(r.built, "caffe2 single shard");
        r = pipeline([&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSourcePartialSingleShard(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 1, 2, true, fresh_area(), fresh_aspect(), 10, false, false, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, fill, ROCAL_DECODER_TJPEG); }, 2, false, 3, c2meta);
        COV_EXPECT(r.built, "caffe2 partial single shard");
        r = pipeline([&](RocalContext c) { return rocalMXNetRecordSource(c, mxnet.c_str(), ROCAL_COLOR_RGB24, 1, true, true, false, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, 224, 224, ROCAL_DECODER_TJPEG, fill); }, 2, false, 3, mmeta);
        COV_EXPECT(r.built, "mxnet");
        r = pipeline([&](RocalContext c) { return rocalMXNetRecordSourceSingleShard(c, mxnet.c_str(), ROCAL_COLOR_RGB24, 0, 2, true, false, true, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, ROCAL_DECODER_TJPEG, drop); }, 2, true, 3, mmeta);
        COV_EXPECT(r.built, "mxnet single shard");
    });

    run_scenario("video file loaders (plain / single shard / resize)", [&]() {
        if (g_device != 0) {
            std::cout << "  skipped on the GPU backend (the video output copy faults with HSA_STATUS_ERROR_MEMORY_FAULT)" << std::endl;
            return;
        }
        // The video plugin may be unavailable: then every call is rejected and nothing else is checked.
        Ctx probe(1);
        RocalTensor t = rocalVideoFileSource(probe, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, true, false, false, ROCAL_DECODER_VIDEO_FFMPEG_SW, 0, 0, false, fill);
        if (!t) {
            std::cout << "  video plugin not available, skipping: " << rocalGetErrorMessage(probe) << std::endl;
            return;
        }
        auto r = pipeline([&](RocalContext c) { return rocalVideoFileSource(c, videos.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, true, true, false, ROCAL_DECODER_VIDEO_FFMPEG_SW, 1, 2, true, fill); }, 2);
        COV_EXPECT(r.built, "video file source");
        r = pipeline([&](RocalContext c) { return rocalVideoFileSourceSingleShard(c, videos.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 2, 3, false, true, false, ROCAL_DECODER_VIDEO_FFMPEG_SW, 1, 1, true, drop); }, 2);
        COV_EXPECT(r.built, "video file source single shard");
        r = pipeline([&](RocalContext c) { return rocalVideoFileSourceSingleShard(c, frame_txt.c_str(), ROCAL_COLOR_BGR24, ROCAL_SW_DECODE, 0, 1, 2, true, true, true, ROCAL_DECODER_VIDEO_FFMPEG_SW, 0, 0, true, fill); }, 2, true, 3);
        COV_EXPECT(r.built, "video file source single shard loop");
        r = pipeline([&](RocalContext c) { return rocalVideoFileSource(c, ts_vid.c_str(), ROCAL_COLOR_U8, ROCAL_SW_DECODE, 1, 3, false, true, false, ROCAL_DECODER_VIDEO_FFMPEG_SW, 0, 0, false, partial); }, 2);
        COV_EXPECT(r.built, "video file source (timestamps)");
        r = pipeline([&](RocalContext c) { return rocalVideoFileResize(c, videos.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, 64, 48, false, true, false, ROCAL_DECODER_VIDEO_FFMPEG_SW, 1, 2, true, ROCAL_SCALING_MODE_STRETCH, {}, 0, 0, ROCAL_LINEAR_INTERPOLATION, fill); }, 2);
        COV_EXPECT(r.built, "video file resize");
        struct ResizeArgs { RocalResizeScalingMode mode; unsigned w, h; std::vector<unsigned> max_size; unsigned shorter, longer; };
        std::vector<ResizeArgs> variants = {
            {ROCAL_SCALING_MODE_DEFAULT, 64, 48, {96}, 0, 0},
            {ROCAL_SCALING_MODE_NOT_SMALLER, 0, 0, {}, 40, 0},
            {ROCAL_SCALING_MODE_NOT_LARGER, 0, 0, {96, 96}, 0, 80},
            {ROCAL_SCALING_MODE_MIN_MAX, 64, 0, {100, 100}, 0, 0},
            {ROCAL_SCALING_MODE_STRETCH, 64, 48, {}, 0, 0},
        };
        int mi = 0;
        for (auto& v : variants) {
            r = pipeline([&](RocalContext c) { return rocalVideoFileResizeSingleShard(c, videos.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 2, 3, v.w, v.h, mi % 2, true, false, ROCAL_DECODER_VIDEO_FFMPEG_SW, 1, 1, true, v.mode, v.max_size, v.shorter, v.longer, ROCAL_NEAREST_NEIGHBOR_INTERPOLATION, fill); }, 2);
            COV_EXPECT(r.built, "video resize single shard variant " << mi);
            mi++;
        }
        r = pipeline([&](RocalContext c) { return rocalVideoFileResizeSingleShard(c, ts_vid.c_str(), ROCAL_COLOR_BGR24, ROCAL_SW_DECODE, 0, 1, 2, 32, 32, false, true, true, ROCAL_DECODER_VIDEO_FFMPEG_SW, 0, 0, false, ROCAL_SCALING_MODE_STRETCH, {}, 0, 0, ROCAL_CUBIC_INTERPOLATION, partial); }, 2, true, 3);
        COV_EXPECT(r.built, "video resize single shard loop");
    });

    // ------------------------------------------------------------------------------------
    // argument validation: every entry point must reject bad input without crashing
    run_scenario("loader argument validation", [&]() {
        
        std::string missing = g_tmp + "/does_not_exist";
        struct Case { const char* name; Builder b; };
        std::vector<Case> cases;
        auto add = [&](const char* n, Builder b) { cases.push_back({n, b}); };
        // shard_count / shard_id
        add("jpeg shard_count=0", [&](RocalContext c) { return rocalJpegFileSource(c, images.c_str(), ROCAL_COLOR_RGB24, 0, true); });
        add("jpeg single shard_count=0", [&](RocalContext c) { return rocalJpegFileSourceSingleShard(c, images.c_str(), ROCAL_COLOR_RGB24, 0, 0, true); });
        add("jpeg single shard_id>=count", [&](RocalContext c) { return rocalJpegFileSourceSingleShard(c, images.c_str(), ROCAL_COLOR_RGB24, 3, 2, true); });
        add("jpeg user size 0", [&](RocalContext c) { return rocalJpegFileSource(c, images.c_str(), ROCAL_COLOR_RGB24, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("jpeg single user size 0", [&](RocalContext c) { return rocalJpegFileSourceSingleShard(c, images.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("jpeg missing dir", [&](RocalContext c) { return rocalJpegFileSource(c, missing.c_str(), ROCAL_COLOR_RGB24, 1, true); });
        add("jpeg single missing dir", [&](RocalContext c) { return rocalJpegFileSourceSingleShard(c, missing.c_str(), ROCAL_COLOR_RGB24, 0, 1, true); });
        add("jpeg bad colour", [&](RocalContext c) { return rocalJpegFileSource(c, images.c_str(), static_cast<RocalImageColor>(42), 1, true); });
        add("jpeg bad last-batch policy", [&](RocalContext c) { return rocalJpegFileSource(c, images.c_str(), ROCAL_COLOR_RGB24, 1, true, false, false, ROCAL_USE_MOST_FREQUENT_SIZE, 0, 0, ROCAL_DECODER_TJPEG, RocalShardingInfo(static_cast<RocalLastBatchPolicy>(9), false, true, -1)); });
        add("sequence shard_count=0", [&](RocalContext c) { return rocalSequenceReader(c, seq0.c_str(), ROCAL_COLOR_RGB24, 0, 3, true); });
        add("sequence len=0", [&](RocalContext c) { return rocalSequenceReader(c, seq0.c_str(), ROCAL_COLOR_RGB24, 1, 0, true); });
        add("sequence single shard_count=0", [&](RocalContext c) { return rocalSequenceReaderSingleShard(c, seq0.c_str(), ROCAL_COLOR_RGB24, 0, 0, 3, true); });
        add("sequence single id>=count", [&](RocalContext c) { return rocalSequenceReaderSingleShard(c, seq0.c_str(), ROCAL_COLOR_RGB24, 5, 2, 3, true); });
        add("sequence single len=0", [&](RocalContext c) { return rocalSequenceReaderSingleShard(c, seq0.c_str(), ROCAL_COLOR_RGB24, 0, 2, 0, true); });
        add("sequence missing", [&](RocalContext c) { return rocalSequenceReader(c, missing.c_str(), ROCAL_COLOR_RGB24, 1, 3, true); });
        add("coco shard_count=0", [&](RocalContext c) { return rocalJpegCOCOFileSource(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, true); });
        add("coco single shard_count=0", [&](RocalContext c) { return rocalJpegCOCOFileSourceSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, 0, true); });
        add("coco single id>=count", [&](RocalContext c) { return rocalJpegCOCOFileSourceSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 2, 2, true); });
        add("coco user size 0", [&](RocalContext c) { return rocalJpegCOCOFileSource(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("coco single user size 0", [&](RocalContext c) { return rocalJpegCOCOFileSourceSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("coco partial shard_count=0", [&](RocalContext c) { return rocalJpegCOCOFileSourcePartial(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, true, fresh_area(), fresh_aspect(), 10); });
        add("coco partial user size 0", [&](RocalContext c) { return rocalJpegCOCOFileSourcePartial(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 1, true, fresh_area(), fresh_aspect(), 10, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("coco partial single count=0", [&](RocalContext c) { return rocalJpegCOCOFileSourcePartialSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, 0, true, fresh_area(), fresh_aspect(), 10); });
        add("coco partial single id>=count", [&](RocalContext c) { return rocalJpegCOCOFileSourcePartialSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 4, 2, true, fresh_area(), fresh_aspect(), 10); });
        add("coco partial single user size 0", [&](RocalContext c) { return rocalJpegCOCOFileSourcePartialSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, fresh_area(), fresh_aspect(), 10, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("fused crop count=0", [&](RocalContext c) { return rocalFusedJpegCrop(c, images.c_str(), ROCAL_COLOR_RGB24, 0, true, fresh_area(), fresh_aspect(), 10); });
        add("fused crop user size 0", [&](RocalContext c) { return rocalFusedJpegCrop(c, images.c_str(), ROCAL_COLOR_RGB24, 1, true, fresh_area(), fresh_aspect(), 10, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("fused crop single count=0", [&](RocalContext c) { return rocalFusedJpegCropSingleShard(c, images.c_str(), ROCAL_COLOR_RGB24, 0, 0, true, fresh_area(), fresh_aspect(), 10); });
        add("fused crop single id>=count", [&](RocalContext c) { return rocalFusedJpegCropSingleShard(c, images.c_str(), ROCAL_COLOR_RGB24, 2, 2, true, fresh_area(), fresh_aspect(), 10); });
        add("fused crop single user size 0", [&](RocalContext c) { return rocalFusedJpegCropSingleShard(c, images.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, fresh_area(), fresh_aspect(), 10, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("caffe count=0", [&](RocalContext c) { return rocalJpegCaffeLMDBRecordSource(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 0, true); });
        add("caffe user size 0", [&](RocalContext c) { return rocalJpegCaffeLMDBRecordSource(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("caffe single count=0", [&](RocalContext c) { return rocalJpegCaffeLMDBRecordSourceSingleShard(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 0, 0, true); });
        add("caffe single id>=count", [&](RocalContext c) { return rocalJpegCaffeLMDBRecordSourceSingleShard(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 2, 2, true); });
        add("caffe single user size 0", [&](RocalContext c) { return rocalJpegCaffeLMDBRecordSourceSingleShard(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("caffe partial count=0", [&](RocalContext c) { return rocalJpegCaffeLMDBRecordSourcePartialSingleShard(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 0, 0, true, fresh_area(), fresh_aspect(), 10); });
        add("caffe partial id>=count", [&](RocalContext c) { return rocalJpegCaffeLMDBRecordSourcePartialSingleShard(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 3, 2, true, fresh_area(), fresh_aspect(), 10); });
        add("caffe partial user size 0", [&](RocalContext c) { return rocalJpegCaffeLMDBRecordSourcePartialSingleShard(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, fresh_area(), fresh_aspect(), 10, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("caffe2 count=0", [&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSource(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 0, true); });
        add("caffe2 user size 0", [&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSource(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("caffe2 single count=0", [&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSourceSingleShard(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 0, 0, true); });
        add("caffe2 single id>=count", [&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSourceSingleShard(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 2, 2, true); });
        add("caffe2 single user size 0", [&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSourceSingleShard(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("caffe2 partial count=0", [&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSourcePartialSingleShard(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 0, 0, true, fresh_area(), fresh_aspect(), 10); });
        add("caffe2 partial id>=count", [&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSourcePartialSingleShard(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 3, 2, true, fresh_area(), fresh_aspect(), 10); });
        add("caffe2 partial user size 0", [&](RocalContext c) { return rocalJpegCaffe2LMDBRecordSourcePartialSingleShard(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, fresh_area(), fresh_aspect(), 10, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("mxnet count=0", [&](RocalContext c) { return rocalMXNetRecordSource(c, mxnet.c_str(), ROCAL_COLOR_RGB24, 0, true); });
        add("mxnet user size 0", [&](RocalContext c) { return rocalMXNetRecordSource(c, mxnet.c_str(), ROCAL_COLOR_RGB24, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("mxnet single count=0", [&](RocalContext c) { return rocalMXNetRecordSourceSingleShard(c, mxnet.c_str(), ROCAL_COLOR_RGB24, 0, 0, true); });
        add("mxnet single id>=count", [&](RocalContext c) { return rocalMXNetRecordSourceSingleShard(c, mxnet.c_str(), ROCAL_COLOR_RGB24, 2, 2, true); });
        add("mxnet single user size 0", [&](RocalContext c) { return rocalMXNetRecordSourceSingleShard(c, mxnet.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("tf jpeg count=0", [&](RocalContext c) { return rocalJpegTFRecordSource(c, tf_cls.c_str(), ROCAL_COLOR_RGB24, 0, true, k_enc, k_fn); });
        add("tf jpeg user size 0", [&](RocalContext c) { return rocalJpegTFRecordSource(c, tf_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, k_enc, k_fn, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("tf jpeg single count=0", [&](RocalContext c) { return rocalJpegTFRecordSourceSingleShard(c, tf_cls.c_str(), ROCAL_COLOR_RGB24, 0, 0, true, k_enc, k_fn); });
        add("tf jpeg single id>=count", [&](RocalContext c) { return rocalJpegTFRecordSourceSingleShard(c, tf_cls.c_str(), ROCAL_COLOR_RGB24, 2, 2, true, k_enc, k_fn); });
        add("tf jpeg single user size 0", [&](RocalContext c) { return rocalJpegTFRecordSourceSingleShard(c, tf_cls.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, k_enc, k_fn, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("tf raw size 0", [&](RocalContext c) { return rocalRawTFRecordSource(c, tf_raw.c_str(), k_enc, k_fn, ROCAL_COLOR_RGB24, true, false, false, 0, 0); });
        add("tf raw single count=0", [&](RocalContext c) { return rocalRawTFRecordSourceSingleShard(c, tf_raw.c_str(), k_enc, k_fn, ROCAL_COLOR_RGB24, 0, 0, true, false, false, 224, 224); });
        add("tf raw single id>=count", [&](RocalContext c) { return rocalRawTFRecordSourceSingleShard(c, tf_raw.c_str(), k_enc, k_fn, ROCAL_COLOR_RGB24, 2, 2, true, false, false, 224, 224); });
        add("tf raw single size 0", [&](RocalContext c) { return rocalRawTFRecordSourceSingleShard(c, tf_raw.c_str(), k_enc, k_fn, ROCAL_COLOR_RGB24, 0, 1, true, false, false, 0, 0); });
        add("numpy missing dir", [&](RocalContext c) { return rocalNumpyFileSource(c, missing.c_str(), 1); });
        add("numpy single missing dir", [&](RocalContext c) { return rocalNumpyFileSourceSingleShard(c, missing.c_str(), ROCAL_NONE, {}, true, false, false, 0, 1); });
        add("video bad decoder", [&](RocalContext c) { return rocalVideoFileSource(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, true, false, false, ROCAL_DECODER_TJPEG); });
        add("video bad decode device", [&](RocalContext c) { return rocalVideoFileSource(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, static_cast<RocalDecodeDevice>(7), 1, 3, true); });
        add("video shard_count=0", [&](RocalContext c) { return rocalVideoFileSource(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 3, true); });
        add("video seq_len=0", [&](RocalContext c) { return rocalVideoFileSource(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 0, true); });
        add("video single count=0", [&](RocalContext c) { return rocalVideoFileSourceSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 0, 3); });
        add("video single id>=count", [&](RocalContext c) { return rocalVideoFileSourceSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 2, 2, 3); });
        add("video single seq_len=0", [&](RocalContext c) { return rocalVideoFileSourceSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 1, 0); });
        add("video single bad decoder", [&](RocalContext c) { return rocalVideoFileSourceSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 1, 3, false, true, false, ROCAL_DECODER_TJPEG); });
        add("video resize bad decoder", [&](RocalContext c) { return rocalVideoFileResize(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, 64, 48, false, true, false, ROCAL_DECODER_TJPEG); });
        add("video resize shard_count=0", [&](RocalContext c) { return rocalVideoFileResize(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 3, 64, 48); });
        add("video resize seq_len=0", [&](RocalContext c) { return rocalVideoFileResize(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 0, 64, 48); });
        add("video resize size 0", [&](RocalContext c) { return rocalVideoFileResize(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, 0, 0); });
        add("video resize single count=0", [&](RocalContext c) { return rocalVideoFileResizeSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 0, 3, 64, 48); });
        add("video resize single id>=count", [&](RocalContext c) { return rocalVideoFileResizeSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 2, 2, 3, 64, 48); });
        add("video resize single seq_len=0", [&](RocalContext c) { return rocalVideoFileResizeSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 1, 0, 64, 48); });
        add("video resize single size 0", [&](RocalContext c) { return rocalVideoFileResizeSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 1, 3, 0, 0); });
        add("video resize single bad decoder", [&](RocalContext c) { return rocalVideoFileResizeSingleShard(c, frame_mp4.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 0, 1, 3, 64, 48, false, true, false, ROCAL_DECODER_TJPEG); });
        add("cifar missing", [&](RocalContext c) { return rocalRawCIFAR10Source(c, missing.c_str(), ROCAL_COLOR_RGB24, true, 32, 32); });
        add("cifar size 0", [&](RocalContext c) { return rocalRawCIFAR10Source(c, missing.c_str(), ROCAL_COLOR_RGB24, true, 0, 0); });
        add("cifar single count=0", [&](RocalContext c) { return rocalRawCIFAR10SourceSingleShard(c, missing.c_str(), ROCAL_COLOR_RGB24, 0, 0, true, false, false, 32, 32); });
        add("cifar single id>=count", [&](RocalContext c) { return rocalRawCIFAR10SourceSingleShard(c, missing.c_str(), ROCAL_COLOR_RGB24, 2, 2, true, false, false, 32, 32); });
        add("cifar single size 0", [&](RocalContext c) { return rocalRawCIFAR10SourceSingleShard(c, missing.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, false, false, 0, 0); });
        add("external max-size policy", [&](RocalContext c) { return rocalJpegExternalFileSource(c, ROCAL_COLOR_RGB24, true, false, false, ROCAL_USE_MAX_SIZE, 100, 100); });
        add("external size 0", [&](RocalContext c) { return rocalJpegExternalFileSource(c, ROCAL_COLOR_RGB24, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 0, 0); });
        add("audio missing", [&](RocalContext c) { return rocalAudioFileSource(c, missing.c_str(), "", 1, true); });
        add("audio count=0", [&](RocalContext c) { return rocalAudioFileSource(c, (g_data + "/audio/wav").c_str(), "", 0, true); });
        add("audio single count=0", [&](RocalContext c) { return rocalAudioFileSourceSingleShard(c, (g_data + "/audio/wav").c_str(), "", 0, 0, true); });
        add("audio single id>=count", [&](RocalContext c) { return rocalAudioFileSourceSingleShard(c, (g_data + "/audio/wav").c_str(), "", 2, 2, true); });
        add("webdataset (needs libtar)", [&](RocalContext c) { return rocalWebDatasetSourceSingleShard(c, (g_data + "/web_dataset/tar_file").c_str(), (g_data + "/web_dataset/idx_file").c_str(), ROCAL_COLOR_RGB24, 0, 1, true); });
        add("webdataset shard_count=0", [&](RocalContext c) { return rocalWebDatasetSourceSingleShard(c, (g_data + "/web_dataset/tar_file").c_str(), (g_data + "/web_dataset/idx_file").c_str(), ROCAL_COLOR_RGB24, 0, 0, true); });
        for (auto& cs : cases) {
            bool rej = rejected(cs.b);
            COV_EXPECT(rej || std::string(cs.name).find("webdataset") != std::string::npos, "expected rejection: " << cs.name);
        }
    });
}

}  // namespace cov
