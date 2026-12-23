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

// Scenarios for the metadata API: label / bounding-box / mask / keypoint readers, the getters used after
// rocalRun(), RandomBBoxCrop / BoxEncoder / BoxIouMatcher and the failure paths of every reader.
#include "coverage_extended.h"

namespace cov {

namespace {

enum class Kind { None, Labels, Detection, Keypoints, Segmentation, BoxEncoder, Matcher, Video };

bool read_anchors(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    size_t n = static_cast<size_t>(f.tellg()) / sizeof(float);
    out.resize(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), n * sizeof(float));
    return true;
}

void touch_getters(RocalContext c, Kind kind, size_t batch) {
    std::vector<int> name_len(batch + 1, 0);
    unsigned len = rocalGetImageNameLen(c, name_len.data());
    std::vector<char> name(len + 2, 0);
    rocalGetImageName(c, name.data());
    switch (kind) {
        case Kind::Labels: {
            RocalTensorList labels = rocalGetImageLabels(c);
            COV_EXPECT(labels != nullptr && labels->size() > 0, "labels available");
            std::vector<int> one_hot(batch * 1000, 0);
            rocalGetOneHotImageLabels(c, one_hot.data(), 1000, ROCAL_MEMCPY_HOST);
            break;
        }
        case Kind::Detection: {
            RocalTensorList l = rocalGetBoundingBoxLabel(c);
            RocalTensorList b = rocalGetBoundingBoxCords(c);
            COV_EXPECT(l != nullptr && b != nullptr, "bbox lists");
            std::vector<int> sizes(batch * 2 + 2);
            rocalGetImageSizes(c, sizes.data());
            rocalGetROIImageSizes(c, sizes.data());
            std::vector<int> ids(batch + 1);
            rocalGetImageId(c, ids.data());
            break;
        }
        case Kind::Matcher: {
            RocalTensorList l = rocalGetBoundingBoxLabel(c);
            RocalTensorList b = rocalGetBoundingBoxCords(c);
            (void)l; (void)b;
            RocalTensorList m = rocalGetMatchedIndices(c);
            COV_EXPECT(m != nullptr, "matched indices");
            break;
        }
        case Kind::Keypoints: {
            RocalJointsData* joints = nullptr;
            rocalGetJointsDataPtr(c, &joints);
            COV_EXPECT(joints != nullptr, "joints data");
            break;
        }
        case Kind::Segmentation: {
            std::vector<int> ids(batch + 1);
            rocalGetImageId(c, ids.data());
            RocalTensorList l = rocalGetBoundingBoxLabel(c);
            std::vector<int> sizes(batch * 2 + 2);
            rocalGetROIImageSizes(c, sizes.data());
            int count = rocalGetBoundingBoxCount(c);
            std::vector<int> mask_count(count > 0 ? count : 1);
            int mask_size = rocalGetMaskCount(c, mask_count.data());
            std::vector<int> polys(mask_size > 0 ? mask_size : 1);
            RocalTensorList md = rocalGetMaskCoordinates(c, polys.data());
            COV_EXPECT(l != nullptr && md != nullptr, "mask data");
            break;
        }
        case Kind::BoxEncoder: {
            const int anchors = 8732;
            rocalGetEncodedBoxesAndLables(c, static_cast<int>(batch) * anchors);
            std::vector<float> boxes(batch * anchors * 4);
            std::vector<int> labels(batch * anchors);
            rocalCopyEncodedBoxesAndLables(c, boxes.data(), labels.data());
            break;
        }
        case Kind::Video: {
            std::vector<unsigned> start(batch + 1);
            rocalGetSequenceStartFrameNumber(c, start.data());
            std::vector<float> ts(batch * 8 + 8);
            rocalGetSequenceFrameTimestamps(c, ts.data());
            break;
        }
        default:
            break;
    }
}

struct MetaRun {
    bool built = false;
    int batches = 0;
};

MetaRun run_meta_pipeline(Kind kind, const std::function<RocalTensor(RocalContext)>& setup, size_t batch = 2,
                          int iters = 3, bool loop = true) {
    MetaRun r;
    Ctx c(batch);
    if (!c.ok()) return r;
    RocalTensor t = nullptr;
    try {
        t = setup(c);
    } catch (const std::exception& e) {
        std::cout << "  setup threw: " << e.what() << std::endl;
        return r;
    }
    if (!t) {
        std::cout << "  setup failed: " << rocalGetErrorMessage(c) << std::endl;
        return r;
    }
    if (rocalVerify(c) != ROCAL_OK) {
        std::cout << "  verify failed: " << rocalGetErrorMessage(c) << std::endl;
        return r;
    }
    r.built = true;
    for (int i = 0; i < iters; i++) {
        if (!loop && rocalGetRemainingImages(c) < batch) break;
        if (rocalRun(c) != 0) {
            std::cout << "  run failed: " << rocalGetErrorMessage(c) << std::endl;
            r.built = false;
            return r;
        }
        auto out = rocalGetOutputTensors(c);
        (void)out;
        try {
            touch_getters(c, kind, batch);
        } catch (const std::exception& e) {
            std::cout << "  getter threw: " << e.what() << std::endl;
            r.built = false;
            return r;
        }
        r.batches++;
    }
    return r;
}

}  // namespace

void run_meta() {
    const std::string images = g_data + "/coco/coco_10_img/images";
    const std::string coco_json = g_data + "/coco/coco_10_img/annotations/coco_data.json";
    const std::string kp_dir = g_data + "/coco/coco_10_img_keypoints/person_keypoints_10images_val2017";
    const std::string kp_json = g_data + "/coco/coco_10_img_keypoints/annotations/person_keypoints_val2017.json";
    const std::string labels_dir = g_data + "/images_jpg/labels_folder";
    const std::string tf_cls = g_data + "/tf/classification/";
    const std::string tf_det = g_data + "/tf/detection/";
    const std::string caffe_cls = g_data + "/caffe/classification/";
    const std::string caffe_det = g_data + "/caffe/detection/";
    const std::string caffe2_cls = g_data + "/caffe2/classification/";
    const std::string caffe2_det = g_data + "/caffe2/detection/";
    const std::string mxnet = g_data + "/mxnet/";
    const std::string videos = g_data + "/video_and_sequence_samples/labelled_videos";
    const std::string frame_txt = g_data + "/video_and_sequence_samples/test_frame/test_frame_num.txt";
    const std::string ts_txt = g_data + "/video_and_sequence_samples/test_timestamps/test_timestamps.txt";
    RocalShardingInfo fill(ROCAL_LAST_BATCH_FILL, true, true, -1);

    // Known library defects: each case runs in a forked child (see known_defect in coverage_extended.h).
    known_defect("box_encoder_coco",
                 "rocalBoxEncoder with a COCO reader segfaults in RingBuffer::initBoxEncoderMetaData (ring_buffer.cpp:206)", [&]() {
        Ctx c(2);
        if (!c.ok()) return false;
        rocalCreateCOCOReader(c, coco_json.c_str(), true, false, true, false, false, true, true);
        rocalJpegCOCOFileSource(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
        std::vector<float> anchors = {0.f, 0.f, 0.5f, 0.5f, 0.25f, 0.25f, 0.75f, 0.75f}, means = {0, 0, 0, 0}, stds = {1, 1, 1, 1};
        rocalBoxEncoder(c, anchors, 0.5f, means, stds, false, 1.0f);
        return rocalVerify(c) == ROCAL_OK && rocalRun(c) == 0;
    });
    for (int bbox_cords = 0; bbox_cords < 2; bbox_cords++) {
        known_defect(bbox_cords ? "bbox_cords_without_bbox_reader" : "bbox_labels_without_bbox_reader",
                     bbox_cords ? "rocalGetBoundingBoxCords on a pipeline with only a label reader segfaults in RingBuffer::get_meta_read_buffers (ring_buffer.cpp:84)"
                                : "rocalGetBoundingBoxLabel on a pipeline with only a label reader segfaults in RingBuffer::get_meta_read_buffers (ring_buffer.cpp:84)",
                     [&, bbox_cords]() {
            Ctx c(2);
            if (!c.ok()) return false;
            rocalJpegFileSource(c, labels_dir.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
            if (rocalVerify(c) != ROCAL_OK || rocalRun(c) != 0) return false;
            RocalTensorList l = bbox_cords ? rocalGetBoundingBoxCords(c) : rocalGetBoundingBoxLabel(c);
            (void)l;  // reaching this line means the call returned (an empty list or nullptr is the correct answer)
            return true;
        });
    }

    auto jpeg_cls = [&](RocalContext c, const std::string& dir, bool shuffle = false) {
        return rocalJpegFileSource(c, dir.c_str(), ROCAL_COLOR_RGB24, 1, true, shuffle, true, ROCAL_USE_USER_GIVEN_SIZE, 300, 300);
    };

    run_scenario("label readers (folders / file list / caffe / caffe2 / mxnet / tf)", [&]() {
        auto r = run_meta_pipeline(Kind::Labels, [&](RocalContext c) {
            rocalCreateLabelReader(c, labels_dir.c_str());
            return jpeg_cls(c, labels_dir, true);
        });
        COV_EXPECT(r.built && r.batches == 3, "label reader (folders)");
        // text file label reader
        std::string list = g_tmp + "/file_list.txt";
        {
            std::ofstream f(list);
            f << "0/resize_416x416_0019.JPEG 0\n0/resize_416x416_0010.JPEG 0\n1/resize_416x416_0094.JPEG 1\n1/resize_416x416_0082.JPEG 1\n";
        }
        r = run_meta_pipeline(Kind::Labels, [&](RocalContext c) {
            rocalCreateLabelReader(c, labels_dir.c_str(), list.c_str());
            return jpeg_cls(c, labels_dir);
        });
        r = run_meta_pipeline(Kind::Labels, [&](RocalContext c) {
            rocalCreateTextFileBasedLabelReader(c, list.c_str());
            return jpeg_cls(c, labels_dir);
        });
        r = run_meta_pipeline(Kind::Labels, [&](RocalContext c) {
            rocalCreateCaffeLMDBLabelReader(c, caffe_cls.c_str());
            return rocalJpegCaffeLMDBRecordSource(c, caffe_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, true, true, ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
        });
        COV_EXPECT(r.built, "caffe labels");
        r = run_meta_pipeline(Kind::Labels, [&](RocalContext c) {
            rocalCreateCaffe2LMDBLabelReader(c, caffe2_cls.c_str(), true);
            return rocalJpegCaffe2LMDBRecordSource(c, caffe2_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, true, true, ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
        });
        COV_EXPECT(r.built, "caffe2 labels");
        r = run_meta_pipeline(Kind::Labels, [&](RocalContext c) {
            rocalCreateMXNetReader(c, mxnet.c_str(), true);
            return rocalMXNetRecordSource(c, mxnet.c_str(), ROCAL_COLOR_RGB24, 1, true, true, true, ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
        });
        COV_EXPECT(r.built, "mxnet labels");
        r = run_meta_pipeline(Kind::Labels, [&](RocalContext c) {
            rocalCreateTFReader(c, tf_cls.c_str(), true, "image/class/label", "image/filename");
            return rocalJpegTFRecordSource(c, tf_cls.c_str(), ROCAL_COLOR_RGB24, 1, true, "image/encoded", "image/filename", true, true, ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
        });
        COV_EXPECT(r.built, "tf labels");
    });

    run_scenario("detection readers (coco / tf / caffe / caffe2)", [&]() {
        auto r = run_meta_pipeline(Kind::Detection, [&](RocalContext c) {
            rocalCreateCOCOReader(c, coco_json.c_str(), true);
            return rocalJpegCOCOFileSource(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
        });
        COV_EXPECT(r.built, "coco detection ltrb");
        r = run_meta_pipeline(Kind::Detection, [&](RocalContext c) {
            rocalCreateCOCOReader(c, coco_json.c_str(), true, false, false, false, true, false);  // xywh, avoid class remapping
            return rocalJpegCOCOFileSource(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 1, true, true, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
        });
        COV_EXPECT(r.built, "coco detection xywh");
        r = run_meta_pipeline(Kind::Detection, [&](RocalContext c) {
            rocalCreateTFReaderDetection(c, tf_det.c_str(), true, "image/object/class/label", "image/object/class/text", "image/object/bbox/xmin", "image/object/bbox/ymin", "image/object/bbox/xmax", "image/object/bbox/ymax", "image/filename");
            return rocalJpegTFRecordSource(c, tf_det.c_str(), ROCAL_COLOR_RGB24, 1, true, "image/encoded", "image/filename", false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
        });
        COV_EXPECT(r.built, "tf detection");
        r = run_meta_pipeline(Kind::Detection, [&](RocalContext c) {
            rocalCreateCaffeLMDBReaderDetection(c, caffe_det.c_str());
            return rocalJpegCaffeLMDBRecordSource(c, caffe_det.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
        });
        COV_EXPECT(r.built, "caffe detection");
        r = run_meta_pipeline(Kind::Detection, [&](RocalContext c) {
            rocalCreateCaffe2LMDBReaderDetection(c, caffe2_det.c_str(), true);
            return rocalJpegCaffe2LMDBRecordSource(c, caffe2_det.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
        });
        COV_EXPECT(r.built, "caffe2 detection");
    });

    run_scenario("coco: masks, keypoints, box encoder / matcher, aspect ratio grouping", [&]() {
        auto r = run_meta_pipeline(Kind::Segmentation, [&](RocalContext c) {
            rocalCreateCOCOReader(c, kp_json.c_str(), true, true, true, false, false, true);
            return rocalJpegCOCOFileSource(c, kp_dir.c_str(), kp_json.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
        });
        COV_EXPECT(r.built, "coco masks");
        r = run_meta_pipeline(Kind::Keypoints, [&](RocalContext c) {
            rocalCreateCOCOReaderKeyPoints(c, kp_json.c_str(), true, 3.0f, 288, 384);
            return rocalJpegCOCOFileSource(c, kp_dir.c_str(), kp_json.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
        });
        COV_EXPECT(r.built, "coco keypoints");
        std::vector<float> retina_anchors;
        COV_EXPECT(read_anchors(g_data + "/coco/coco_anchors/retinanet_anchors.bin", retina_anchors), "read retinanet anchors");
        // rocalBoxEncoder is exercised by the known_defect case "box_encoder_coco" (it crashes the library).
        r = run_meta_pipeline(Kind::Matcher, [&](RocalContext c) {
            rocalCreateCOCOReader(c, coco_json.c_str(), true, false, true, false, false, true, true);
            auto t = rocalJpegCOCOFileSourceSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
            rocalBoxIouMatcher(c, retina_anchors, 0.5f, 0.4f, true);
            return t;
        });
        COV_EXPECT(r.built, "box iou matcher");
        r = run_meta_pipeline(Kind::Matcher, [&](RocalContext c) {
            rocalCreateCOCOReader(c, coco_json.c_str(), true, false, true, false, false, true, true);
            auto t = rocalJpegCOCOFileSourceSingleShard(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 0, 1, true, true, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
            rocalBoxIouMatcher(c, retina_anchors, 0.6f, 0.3f, false);
            return t;
        });
        COV_EXPECT(r.built, "box iou matcher (no low quality matches)");
    });

    run_scenario("random bbox crop variants", [&]() {
        struct V { bool overlap, no_crop, has_shape; int w, h, attempts, total; bool aspect, scaling; int64_t seed; };
        std::vector<V> vs = {
            {true, false, false, 0, 0, 1, 0, false, false, 0},
            {false, false, false, 0, 0, 5, 20, true, true, 7},
            {true, true, false, 0, 0, 1, 0, false, false, 0},
            {false, false, true, 300, 300, 3, 10, true, false, 3},
            {true, false, true, 224, 224, 2, 0, false, true, 5},
        };
        int i = 0;
        for (auto& v : vs) {
            auto r = run_meta_pipeline(Kind::Detection, [&](RocalContext c) {
                rocalCreateCOCOReader(c, coco_json.c_str(), true, false, true);
                RocalFloatParam ar = v.aspect ? rocalCreateFloatUniformRand(0.5f, 2.0f) : nullptr;
                RocalFloatParam sc = v.scaling ? rocalCreateFloatUniformRand(0.3f, 1.0f) : nullptr;
                rocalRandomBBoxCrop(c, v.overlap, v.no_crop, ar, v.has_shape, v.w, v.h, v.attempts, sc, v.total, v.seed);
                std::vector<float> area = {0.08f, 1.0f}, aspect = {0.75f, 1.333f};
                return rocalJpegCOCOFileSourcePartial(c, images.c_str(), coco_json.c_str(), ROCAL_COLOR_RGB24, 1, true, area, aspect, 10, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
            });
            COV_EXPECT(r.built, "random bbox crop variant " << i);
            i++;
        }
    });

    run_scenario("video metadata (labels / frame numbers / timestamps)", [&]() {
        Ctx probe(1);
        RocalTensor t = rocalVideoFileSource(probe, (g_data + "/video_and_sequence_samples/test_frame/test_frame_num.mp4").c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, false, false, false, ROCAL_DECODER_VIDEO_FFMPEG_SW, 0, 0, false);
        if (!t) {
            std::cout << "  video plugin unavailable, skipping" << std::endl;
            return;
        }
        auto r = run_meta_pipeline(Kind::Video, [&](RocalContext c) {
            rocalCreateVideoLabelReader(c, videos.c_str(), 3, 1, 1, false);
            return rocalVideoFileSource(c, videos.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, false, true, true, ROCAL_DECODER_VIDEO_FFMPEG_SW, 1, 1, false);
        });
        COV_EXPECT(r.built, "video label reader");
        r = run_meta_pipeline(Kind::Video, [&](RocalContext c) {
            return rocalVideoFileSource(c, frame_txt.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, false, true, true, ROCAL_DECODER_VIDEO_FFMPEG_SW, 1, 1, true);
        });
        COV_EXPECT(r.built, "frame number file list");
        r = run_meta_pipeline(Kind::Video, [&](RocalContext c) {
            return rocalVideoFileSource(c, ts_txt.c_str(), ROCAL_COLOR_RGB24, ROCAL_SW_DECODE, 1, 3, false, true, true, ROCAL_DECODER_VIDEO_FFMPEG_SW, 1, 1, false);
        });
        COV_EXPECT(r.built, "timestamps file list");
    });

    // cifar10 label reader + loader (dataset located via ROCAL_CIFAR10_PATH)
    run_scenario("cifar10 label reader", [&]() {
        const char* cifar = std::getenv("ROCAL_CIFAR10_PATH");
        if (!cifar || !file_exists(std::string(cifar) + "/data_batch_1.bin")) {
            std::cout << "  ROCAL_CIFAR10_PATH not set, skipping" << std::endl;
            return;
        }
        for (int single = 0; single < 2; single++) {
            auto r = run_meta_pipeline(Kind::Labels, [&](RocalContext c) {
                rocalCreateTextCifar10LabelReader(c, cifar, "data_batch");
                return single ? rocalRawCIFAR10SourceSingleShard(c, cifar, ROCAL_COLOR_RGB24, 0, 1, true, true, true, 32, 32, "data_batch")
                              : rocalRawCIFAR10Source(c, cifar, ROCAL_COLOR_RGB24, true, 32, 32, "data_batch", true);
            }, 4);
            COV_EXPECT(r.built, "cifar10 single=" << single);
        }
    });

    // failure paths
    run_scenario("reader failure paths", [&]() {
        std::string missing = g_tmp + "/missing_reader_input";
        std::string empty_json = g_tmp + "/empty.json";
        std::string bad_json = g_tmp + "/bad.json";
        std::string odd_json = g_tmp + "/odd.json";
        { std::ofstream f(empty_json); }
        { std::ofstream f(bad_json); f << "{ this is not json"; }
        { std::ofstream f(odd_json); f << "{\"images\": [{\"id\": 1, \"width\": 10, \"height\": 10, \"file_name\": \"a.jpg\"}], \"annotations\": [{\"image_id\": 1, \"category_id\": 3, \"bbox\": [1, 2, 3, 4], \"id\": 1, \"area\": 12.0, \"iscrowd\": 0, \"segmentation\": [[1,2,3,4,5,6]]}, {\"image_id\": 1, \"category_id\": 4, \"bbox\": [0, 0, 0, 0], \"id\": 3, \"iscrowd\": 1, \"segmentation\": {\"counts\": [1,2], \"size\": [10,10]}}], \"categories\": [{\"id\": 3, \"name\": \"x\"}, {\"id\": 4, \"name\": \"y\"}], \"flag\": true, \"nothing\": null, \"number\": 12345678901, \"neg\": -4, \"real\": 1.5e3}"; }
        struct Case { const char* name; std::function<void(RocalContext)> fn; };
        std::vector<Case> cases = {
            {"label reader missing dir", [&](RocalContext c) { rocalCreateLabelReader(c, missing.c_str()); }},
            {"video label reader missing", [&](RocalContext c) { rocalCreateVideoLabelReader(c, missing.c_str(), 3, 1, 1); }},
            {"video label reader seq 0", [&](RocalContext c) { rocalCreateVideoLabelReader(c, videos.c_str(), 0, 1, 1); }},
            {"tf reader missing", [&](RocalContext c) { rocalCreateTFReader(c, missing.c_str(), true, "a", "b"); }},
            {"tf detection missing", [&](RocalContext c) { rocalCreateTFReaderDetection(c, missing.c_str(), true, "a", "b", "c", "d", "e", "f", "g"); }},
            {"tf reader wrong keys", [&](RocalContext c) { rocalCreateTFReader(c, tf_cls.c_str(), true, "nope", "nope2"); }},
            {"coco missing", [&](RocalContext c) { rocalCreateCOCOReader(c, missing.c_str(), true); }},
            {"coco empty", [&](RocalContext c) { rocalCreateCOCOReader(c, empty_json.c_str(), true); }},
            {"coco bad json", [&](RocalContext c) { rocalCreateCOCOReader(c, bad_json.c_str(), true); }},
            {"coco odd json", [&](RocalContext c) { rocalCreateCOCOReader(c, odd_json.c_str(), true, true); }},
            {"coco odd json (xywh)", [&](RocalContext c) { rocalCreateCOCOReader(c, odd_json.c_str(), true, false, false, false, true, true); }},
            {"coco keypoints missing", [&](RocalContext c) { rocalCreateCOCOReaderKeyPoints(c, missing.c_str(), true); }},
            {"coco keypoints bad json", [&](RocalContext c) { rocalCreateCOCOReaderKeyPoints(c, bad_json.c_str(), true); }},
            {"coco keypoints odd json", [&](RocalContext c) { rocalCreateCOCOReaderKeyPoints(c, odd_json.c_str(), true); }},
            {"text file label reader missing", [&](RocalContext c) { rocalCreateTextFileBasedLabelReader(c, missing.c_str()); }},
            {"caffe label missing", [&](RocalContext c) { rocalCreateCaffeLMDBLabelReader(c, missing.c_str()); }},
            {"caffe detection missing", [&](RocalContext c) { rocalCreateCaffeLMDBReaderDetection(c, missing.c_str()); }},
            {"caffe2 label missing", [&](RocalContext c) { rocalCreateCaffe2LMDBLabelReader(c, missing.c_str(), true); }},
            {"caffe2 detection missing", [&](RocalContext c) { rocalCreateCaffe2LMDBReaderDetection(c, missing.c_str(), true); }},
            {"caffe label on detection db", [&](RocalContext c) { rocalCreateCaffeLMDBLabelReader(c, caffe_det.c_str()); }},
            {"mxnet missing", [&](RocalContext c) { rocalCreateMXNetReader(c, missing.c_str(), true); }},
            {"cifar10 label reader missing", [&](RocalContext c) { rocalCreateTextCifar10LabelReader(c, missing.c_str(), "data_batch"); }},
            {"webdataset reader missing", [&](RocalContext c) { rocalCreateWebDatasetReader(c, missing.c_str(), missing.c_str(), {{"jpg", "cls"}}, ROCAL_MISSING_COMPONENT_ERROR, true); }},
            {"webdataset reader skip", [&](RocalContext c) { rocalCreateWebDatasetReader(c, (g_data + "/web_dataset/tar_file").c_str(), (g_data + "/web_dataset/idx_file").c_str(), {{"jpg", "jpeg"}, {"cls"}}, ROCAL_MISSING_COMPONENT_SKIP, true); }},
            {"webdataset reader empty", [&](RocalContext c) { rocalCreateWebDatasetReader(c, (g_data + "/web_dataset/tar_file").c_str(), (g_data + "/web_dataset/idx_file").c_str(), {{"jpg"}}, ROCAL_MISSING_COMPONENT_EMPTY, false); }},
            {"second reader", [&](RocalContext c) {
                 rocalCreateLabelReader(c, labels_dir.c_str());
                 rocalCreateCOCOReader(c, coco_json.c_str(), true);
             }},
            {"second reader (tf)", [&](RocalContext c) {
                 rocalCreateCOCOReader(c, coco_json.c_str(), true);
                 rocalCreateTFReader(c, tf_cls.c_str(), true, "image/class/label", "image/filename");
             }},
            {"box encoder without reader", [&](RocalContext c) {
                 std::vector<float> a(16, 0.5f), m = {0, 0, 0, 0}, s = {1, 1, 1, 1};
                 rocalBoxEncoder(c, a, 0.5f, m, s);
             }},
            {"box iou matcher without reader", [&](RocalContext c) {
                 std::vector<float> a(16, 0.5f);
                 rocalBoxIouMatcher(c, a, 0.5f, 0.4f);
             }},
            {"random bbox crop without reader", [&](RocalContext c) { rocalRandomBBoxCrop(c, true, false); }},
        };
        COV_EXPECT(cases.size() > 20, "failure case table");
        for (auto& cs : cases) {
            Ctx c(2);
            if (!c.ok()) continue;
            std::cout << "  case: " << cs.name << std::endl;
            try {
                cs.fn(c);
            } catch (const std::exception& e) {
                std::cout << "  (threw: " << e.what() << ")" << std::endl;
            }
        }
    });
}

}  // namespace cov
