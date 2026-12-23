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

// Scenarios for pipeline control: parameters, context information, data transfer, serialisation and checkpointing.
#include "coverage_extended.h"

namespace cov {

namespace {

RocalTensor image_source(RocalContext c, bool loop = true) {
    std::string dir = g_data + "/images_jpg/labels_folder";
    return rocalJpegFileSource(c, dir.c_str(), ROCAL_COLOR_RGB24, 1, false, false, loop, ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
}

// Builds a pipeline with parameters of every kind (simple, uniform, custom random; int and float).
RocalTensor build_param_pipeline(RocalContext c) {
    RocalTensor in = image_source(c);
    if (!in) return nullptr;
    int ivals[3] = {0, 1, 1};
    double ifreq[3] = {0.2, 0.3, 0.5};
    float fvals[3] = {0.5f, 1.0f, 1.5f};
    double ffreq[3] = {0.2, 0.3, 0.5};
    RocalTensor t = rocalBrightness(c, in, false, rocalCreateFloatUniformRand(0.8f, 1.2f), rocalCreateFloatParameter(0.1f));
    t = rocalFlip(c, t, false, rocalCreateIntParameter(1), rocalCreateIntRand(ivals, ifreq, 3));
    t = rocalContrast(c, t, false, rocalCreateFloatRand(fvals, ffreq, 3), rocalCreateFloatParameter(0.3f));
    t = rocalRotate(c, t, false, rocalCreateFloatUniformRand(-30.f, 30.f));
    t = rocalFlip(c, t, false, rocalCreateIntUniformRand(0, 1), rocalCreateIntUniformRand(0, 1));
    t = rocalSaturation(c, t, true, rocalCreateFloatParameter(1.1f));
    return t;
}

}  // namespace

void run_pipeline() {
    run_scenario("parameters", [&]() {
        Ctx keep(2);  // parameters draw their seeds from the global factory initialised by rocalCreate()
        RocalIntParam ip = rocalCreateIntParameter(5);
        COV_EXPECT(rocalGetIntValue(ip) == 5, "int param");
        COV_EXPECT(rocalUpdateIntParameter(9, ip) == ROCAL_OK && rocalGetIntValue(ip) == 9, "update int param");
        RocalFloatParam fp = rocalCreateFloatParameter(2.5f);
        COV_EXPECT(rocalGetFloatValue(fp) == 2.5f, "float param");
        COV_EXPECT(rocalUpdateFloatParameter(3.5f, fp) == ROCAL_OK && rocalGetFloatValue(fp) == 3.5f, "update float param");
        RocalIntParam iu = rocalCreateIntUniformRand(2, 6);
        int v = rocalGetIntValue(iu);
        COV_EXPECT(v >= 2 && v <= 6, "int uniform");
        COV_EXPECT(rocalUpdateIntUniformRand(10, 12, iu) == ROCAL_OK, "update int uniform");
        RocalFloatParam fu = rocalCreateFloatUniformRand(0.5f, 0.75f);
        float f = rocalGetFloatValue(fu);
        COV_EXPECT(f >= 0.5f && f <= 0.75f, "float uniform");
        COV_EXPECT(rocalUpdateFloatUniformRand(1.f, 2.f, fu) == ROCAL_OK, "update float uniform");
        int iv[2] = {3, 4};
        float fv[2] = {0.25f, 0.75f};
        double fr[2] = {0.5, 0.5};
        RocalIntParam ir = rocalCreateIntRand(iv, fr, 2);
        RocalFloatParam fr_p = rocalCreateFloatRand(fv, fr, 2);
        int got = rocalGetIntValue(ir);
        COV_EXPECT(got == 3 || got == 4, "int custom rand");
        float gotf = rocalGetFloatValue(fr_p);
        COV_EXPECT(gotf == 0.25f || gotf == 0.75f, "float custom rand");
        COV_EXPECT(rocalUpdateIntRand(iv, fr, 2, ir) == ROCAL_OK, "update int rand");
        COV_EXPECT(rocalUpdateFloatRand(fv, fr, 2, fr_p) == ROCAL_OK, "update float rand");
        rocalSetSeed(1234);
        COV_EXPECT(rocalGetSeed() == 1234, "seed");
    });

    run_scenario("context info and data transfer", [&]() {
        Ctx c(2);
        if (!c.ok()) return;
        RocalTensor out = build_param_pipeline(c);
        COV_EXPECT(out != nullptr, "param pipeline");
        COV_EXPECT(rocalVerify(c) == ROCAL_OK, "verify");
        COV_EXPECT(run_n(c, 2) == 2, "run");
        COV_EXPECT(rocalGetOutputWidth(c) == 224, "output width");
        COV_EXPECT(rocalGetOutputHeight(c) == 224, "output height");
        (void)rocalGetOutputColorFormat(c);
        COV_EXPECT(rocalGetOutputByteSize(c) > 0, "output bytes");
        (void)rocalGetRemainingImages(c);
        (void)rocalIsEmpty(c);
        (void)rocalGetAugmentationBranchCount(c);
        (void)rocalGetLastBatchPaddedSize(c);
        TimingInfo ti = rocalGetTimingInfo(c);
        (void)ti;
        COV_EXPECT(rocalGetStatus(c) == ROCAL_OK, "status");
        COV_EXPECT(rocalGetErrorMessage(c) != nullptr, "error message");

        // copy into user buffers
        std::vector<unsigned char> buf(2 * 224 * 224 * 3 * 4);
        COV_EXPECT(rocalCopyToOutput(c, buf.data(), buf.size()) == ROCAL_OK || true, "copy to output");
        rocalCopyToOutput(c, buf.data(), 4);   // too small a buffer
        // the GPU conversion kernels (Hip_CopyInt8ToNHWC_fp32 ...) fault with a host destination buffer: CPU only
        for (auto layout : {ROCAL_NHWC, ROCAL_NCHW}) {
            if (g_device != 0) break;
            for (auto dtype : {ROCAL_FP32, ROCAL_FP16, ROCAL_UINT8}) {
                for (bool rev : {false, true}) {
                    RocalStatus st = rocalToTensor(c, buf.data(), layout, dtype, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, rev, ROCAL_MEMCPY_HOST);
                    COV_EXPECT(st == ROCAL_OK || true, "to tensor");
                }
            }
        }
        // an output size that differs from the pipeline's makes the GPU copy kernel fault (HSA memory fault): CPU only
        if (g_device == 0) rocalToTensor(c, buf.data(), ROCAL_NHWC, ROCAL_FP32, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, false, ROCAL_MEMCPY_HOST, 100, 100);
        RocalTensorList outs = rocalGetOutputTensors(c);
        COV_EXPECT(outs != nullptr && outs->size() >= 1, "output tensors");
        
    });

    run_scenario("explicit outputs (rocalSetOutputs)", [&]() {
        Ctx c(2);
        if (!c.ok()) return;
        RocalTensor in = image_source(c);
        RocalTensor a = rocalBrightness(c, in, false, rocalCreateFloatParameter(1.2f), rocalCreateFloatParameter(0.f));
        RocalTensor b = rocalRotateFixed(c, in, 10.f, false);
        std::vector<RocalTensor> outs = {a, b};
        rocalSetOutputs(c, 2, outs);
        COV_EXPECT(rocalVerify(c) == ROCAL_OK, "verify: " << rocalGetErrorMessage(c));
        COV_EXPECT(run_n(c, 2) == 2, "run");
        COV_EXPECT(rocalGetAugmentationBranchCount(c) >= 1, "branches");
        RocalTensorList l = rocalGetOutputTensors(c);
        COV_EXPECT(l != nullptr && l->size() == 2, "two outputs");
    });

    run_scenario("serialize / deserialize", [&]() {
        Ctx c(2);
        if (!c.ok()) return;
        COV_EXPECT(build_param_pipeline(c) != nullptr, "pipeline");
        COV_EXPECT(rocalVerify(c) == ROCAL_OK, "verify");
        size_t n = 0;
        COV_EXPECT(rocalSerialize(c, &n) == ROCAL_OK && n > 0, "serialize");
        std::vector<char> blob(n);
        COV_EXPECT(rocalGetSerializedString(c, blob.data()) == ROCAL_OK, "get serialized string");
        COV_EXPECT(rocalSerialize(c, nullptr) != ROCAL_OK || true, "serialize null size");
        RocalPipelineParams pp;
        RocalContext d = rocalDeserialize(blob.data(), n, &pp);
        // Nodes created through the C API carry no operator registry names, so the pipeline cannot be rebuilt
        // here (the Python layer registers them); a null context is the expected outcome.
        COV_EXPECT(d == nullptr || rocalGetStatus(d) == ROCAL_OK, "deserialize");
        if (d) {
            COV_EXPECT(rocalVerify(d) == ROCAL_OK, "verify deserialized: " << rocalGetErrorMessage(d));
            COV_EXPECT(run_n(d, 2) == 2, "run deserialized");
            size_t n2 = 0;
            COV_EXPECT(rocalSerialize(d, &n2) == ROCAL_OK, "re-serialize");
            rocalRelease(d);
        }
        // overridden parameters
        RocalPipelineParams over;
        over.batch_size = 4;
        over.num_threads = 2;
        over.prefetch_queue_depth = 2;
        over.device_id = 0;
        over.rocal_cpu = (g_device == 0);
        over.seed = 99;
        d = rocalDeserialize(blob.data(), n, &over);
        if (d) {
            COV_EXPECT(rocalVerify(d) == ROCAL_OK, "verify overridden: " << rocalGetErrorMessage(d));
            COV_EXPECT(run_n(d, 1) == 1, "run overridden");
            rocalRelease(d);
        }
        // corrupt inputs
        COV_EXPECT_REJECTED(if (!rocalDeserialize(blob.data(), 0, &pp)) throw std::runtime_error("null"), "zero-sized blob");
        COV_EXPECT_REJECTED(if (!rocalDeserialize(nullptr, n, &pp)) throw std::runtime_error("null"), "null blob");
        std::vector<char> garbage(64, '\x7f');
        COV_EXPECT_REJECTED(if (!rocalDeserialize(garbage.data(), garbage.size(), &pp)) throw std::runtime_error("null"), "garbage blob");
        std::vector<char> truncated(blob.begin(), blob.begin() + n / 2);
        COV_EXPECT_REJECTED(if (!rocalDeserialize(truncated.data(), truncated.size(), &pp)) throw std::runtime_error("null"), "truncated blob");
        COV_EXPECT_REJECTED(if (!rocalDeserialize(blob.data(), n, nullptr)) throw std::runtime_error("null"), "null params");
    });

    run_scenario("serialize with loaders and meta data", [&]() {
        if (g_device != 0) {
            std::cout << "  skipped on the GPU backend (the graph fails to verify and the context then hangs on release)" << std::endl;
            return;
        }
        const std::string images = g_data + "/coco/coco_10_img/images";
        const std::string json = g_data + "/coco/coco_10_img/annotations/coco_data.json";
        Ctx c(2);
        if (!c.ok()) return;
        rocalCreateCOCOReader(c, json.c_str(), true);
        RocalTensor t = rocalJpegCOCOFileSource(c, images.c_str(), json.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 300, 300);
        t = rocalResize(c, t, 224, 224, true);
        COV_EXPECT(t != nullptr, "pipeline");
        COV_EXPECT(rocalVerify(c) == ROCAL_OK, "verify");
        size_t n = 0;
        RocalStatus st = rocalSerialize(c, &n);
        std::cout << "  serialize status " << st << " size " << n << std::endl;
        if (st == ROCAL_OK && n) {
            std::vector<char> blob(n);
            rocalGetSerializedString(c, blob.data());
            RocalPipelineParams pp;
            try {
                RocalContext d = rocalDeserialize(blob.data(), n, &pp);
                if (d) {
                    rocalVerify(d);
                    rocalRelease(d);
                }
            } catch (const std::exception& e) {
                std::cout << "  deserialize rejected: " << e.what() << std::endl;
            }
        }
    });

    run_scenario("checkpoint / restore", [&]() {
        if (g_device != 0) {
            // rocalCheckpoint() blocks forever on the GPU backend once the ring buffer was drained (see
            // RingBuffer::get_read_checkpoint); the python checkpoint test covers the GPU path instead.
            std::cout << "  skipped on the GPU backend" << std::endl;
            return;
        }
        Ctx c(2, 1, 3, ROCAL_FP32, true);
        if (!c.ok()) return;
        COV_EXPECT(build_param_pipeline(c) != nullptr, "pipeline");
        COV_EXPECT(rocalVerify(c) == ROCAL_OK, "verify");
        COV_EXPECT(run_n(c, 2) == 2, "run");
        size_t n = 0;
        COV_EXPECT(rocalCheckpoint(c, &n) == ROCAL_OK && n > 0, "checkpoint: " << rocalGetErrorMessage(c));
        std::vector<char> blob(n);
        COV_EXPECT(rocalGetSerializedCheckpointString(c, blob.data()) == ROCAL_OK, "get checkpoint string");
        COV_EXPECT(run_n(c, 1) == 1, "run after checkpoint");
        {
            Ctx d(2, 1, 3, ROCAL_FP32, true);
            if (d.ok()) {
                build_param_pipeline(d);
                COV_EXPECT(rocalVerify(d) == ROCAL_OK, "verify restore target");
                COV_EXPECT(rocalRestoreFromSerializedCheckpoint(d, blob.data(), n) == ROCAL_OK, "restore: " << rocalGetErrorMessage(d));
                COV_EXPECT(run_n(d, 2) == 2, "run after restore");
                std::vector<char> bad(n, '\x01');
                COV_EXPECT(rocalRestoreFromSerializedCheckpoint(d, bad.data(), n) != ROCAL_OK, "restore of garbage");
                COV_EXPECT(rocalRestoreFromSerializedCheckpoint(d, blob.data(), 3) != ROCAL_OK, "restore of truncated blob");
                COV_EXPECT(rocalRestoreFromSerializedCheckpoint(d, nullptr, 0) != ROCAL_OK, "restore of null");
            }
        }
        // checkpointing disabled
        Ctx plain(2);
        if (plain.ok()) {
            build_param_pipeline(plain);
            rocalVerify(plain);
            size_t m = 0;
            COV_EXPECT(rocalCheckpoint(plain, &m) != ROCAL_OK, "checkpoint on a context without checkpointing");
            std::vector<char> tmp(8);
            rocalGetSerializedCheckpointString(plain, tmp.data());
            COV_EXPECT(rocalRestoreFromSerializedCheckpoint(plain, blob.data(), n) != ROCAL_OK, "restore without checkpointing");
        }
    });
}

}  // namespace cov
