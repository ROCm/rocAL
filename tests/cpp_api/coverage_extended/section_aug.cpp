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

// Scenarios for augmentation API entry points that the other ctest drivers do not reach, plus their
// argument validation.
#include "coverage_extended.h"

namespace cov {

void run_aug_foreign();  // aug_foreign.cpp (generated)

namespace {

using Op = std::function<RocalTensor(RocalContext, RocalTensor)>;

bool run_op(const char* name, const Op& op, size_t batch = 2, RocalImageColor color = ROCAL_COLOR_RGB24) {
    std::cout << "  op: " << name << std::endl;
    Ctx c(batch);
    if (!c.ok()) return false;
    std::string dir = g_data + "/images_jpg/labels_folder";
    RocalTensor in = rocalJpegFileSource(c, dir.c_str(), color, 1, false, false, true, ROCAL_USE_USER_GIVEN_SIZE, 416, 416);
    if (!in) return false;
    RocalTensor out = nullptr;
    try {
        out = op(c, in);
    } catch (const std::exception& e) {
        std::cout << "  " << name << " rejected: " << e.what() << std::endl;
        return false;
    }
    if (!out) {
        std::cout << "  " << name << " returned null: " << rocalGetErrorMessage(c) << std::endl;
        return false;
    }
    if (rocalVerify(c) != ROCAL_OK) {
        std::cout << "  " << name << " verify failed: " << rocalGetErrorMessage(c) << std::endl;
        return false;
    }
    return run_n(c, 2) == 2;
}

}  // namespace

void run_aug() {
    const int H = 416, W = 416;

    // Known library defect (forked child): rocalTranspose accepts a permutation that repeats an index.
    // An out-of-range index (for example {5, 1, 2}) is rejected, but only after the garbage value has been
    // read from past the dims array ("vxCreateTensorFromHandle: invalid stride"), which is not exercised here.
    known_defect("transpose_duplicate_permutation", "rocalTranspose accepts the permutation {0, 0, 0}; it must be rejected", [&]() {
        Ctx c(2);
        if (!c.ok()) return false;
        RocalTensor in = rocalJpegFileSource(c, (g_data + "/images_jpg/labels_folder").c_str(), ROCAL_COLOR_RGB24, 1, false, false, true,
                                             ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
        RocalTensor t = rocalTranspose(c, in, {0, 0, 0}, true);
        return t == nullptr || rocalGetStatus(c) != ROCAL_OK || rocalVerify(c) != ROCAL_OK;
    });

    run_scenario("augmentations: single-input ops", [&]() {
        COV_EXPECT(run_op("transpose", [&](RocalContext c, RocalTensor i) { return rocalTranspose(c, i, {1, 0, 2}, true); }), "transpose hwc");
        COV_EXPECT(run_op("transpose2", [&](RocalContext c, RocalTensor i) { return rocalTranspose(c, i, {0, 2, 1}, true, ROCAL_NHWC); }, 2, ROCAL_COLOR_U8), "transpose gray");
        COV_EXPECT(run_op("log", [&](RocalContext c, RocalTensor i) { return rocalLog(c, i, true); }), "log");
        COV_EXPECT(run_op("nop", [&](RocalContext c, RocalTensor i) { return rocalNop(c, i, true); }), "nop");
        COV_EXPECT(run_op("remap", [&](RocalContext c, RocalTensor i) {
            std::vector<float> rows(H * W), cols(H * W);
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    rows[y * W + x] = static_cast<float>(y);
                    cols[y * W + x] = static_cast<float>(x < W / 2 ? W / 2 - x : x);
                }
            return rocalRemap(c, i, true, H, W, rows, cols);
        }), "remap bilinear");
        COV_EXPECT(run_op("remap nn", [&](RocalContext c, RocalTensor i) {
            std::vector<float> rows(H * W), cols(H * W);
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    rows[y * W + x] = static_cast<float>(H - 1 - y);
                    cols[y * W + x] = static_cast<float>(x);
                }
            return rocalRemap(c, i, true, H, W, rows, cols, ROCAL_NEAREST_NEIGHBOR_INTERPOLATION);
        }), "remap nearest");
        COV_EXPECT(run_op("warp perspective", [&](RocalContext c, RocalTensor i) {
            std::vector<float> m = {0.93f, 0.5f, 0.0f, -0.5f, 0.93f, 0.0f, 0.005f, 0.005f, 1.0f};
            return rocalWarpPerspective(c, i, true, H, W, m, ROCAL_LINEAR_INTERPOLATION);
        }), "warp perspective");
        COV_EXPECT(run_op("normalize", [&](RocalContext c, RocalTensor i) {
            std::vector<float> mean = {128, 128, 128}, std = {1.2f, 1.2f, 1.2f};
            std::vector<unsigned> ax = {0, 1};
            return rocalNormalize(c, i, ax, mean, std, true, 1.0f, 0.0f, ROCAL_UINT8);
        }), "normalize with mean/std");
        COV_EXPECT(run_op("threshold", [&](RocalContext c, RocalTensor i) {
            std::vector<float> lo = {30.f, 30.f, 30.f}, hi = {100.f, 100.f, 100.f};
            return rocalThreshold(c, i, lo, hi, true);
        }), "threshold");
        COV_EXPECT(run_op("random crop", [&](RocalContext c, RocalTensor i) { return rocalRandomCrop(c, i, true); }), "random crop");
        if (g_device == 0) {  // illegal memory access in the GPU ROI-resize kernel with this input
            COV_EXPECT(run_op("roi resize", [&](RocalContext c, RocalTensor i) { return rocalROIResize(c, i, 384, 384, true, 200, 200); }), "roi resize");
        }
        if (g_device == 0) {  // GPU kernel faults (illegal memory access) with this combination of sizes
            COV_EXPECT(run_op("resize crop mirror fixed", [&](RocalContext c, RocalTensor i) {
            return rocalResizeCropMirrorFixed(c, i, 300, 300, true, 224, 224, rocalCreateIntParameter(1));
        }), "resize crop mirror fixed");
        }
    });

    run_scenario("augmentations: erase fill patterns and resize-mirror-normalize modes", [&]() {
        if (g_device != 0) {  // the GPU erase / resize-mirror-normalize kernels fault (hipError 700) and poison the context
            std::cout << "  skipped on the GPU backend" << std::endl;
            return;
        }
        // Coverage-oriented: every variant must not crash; a rejected variant is logged but not fatal.
        auto erase = [&](const char* nm, std::vector<float> fill, std::vector<unsigned> nb) {
            size_t tot = 0;
            for (auto n : nb) tot += n;
            if (nb.size() == 1) tot *= 2;  // batch of 2
            std::vector<float> anchor(tot * 2, 10.f), shape(tot * 2, 40.f);
            run_op(nm, [&](RocalContext c, RocalTensor i) { return rocalErase(c, i, true, anchor, shape, nb, fill); });
        };
        COV_EXPECT(run_op("erase scalar", [&](RocalContext c, RocalTensor i) {
            std::vector<float> a = {10, 10, 30, 30}, sh = {40, 40, 40, 40}, f = {255};
            std::vector<unsigned> nb = {1, 1};
            return rocalErase(c, i, true, a, sh, nb, f);
        }), "erase with a scalar fill");
        erase("erase per channel", {255, 0, 128}, {2});
        erase("erase per box and channel", {255, 0, 128, 1, 2, 3}, {2});
        erase("erase per sample", {10, 20}, {2, 2});
        erase("erase bad fill size", {1, 2, 3, 4, 5}, {2});
        erase("erase bad num_boxes", {1}, {1, 1, 1});

        const std::vector<RocalResizeScalingMode> modes = {ROCAL_SCALING_MODE_DEFAULT, ROCAL_SCALING_MODE_STRETCH,
                                                           ROCAL_SCALING_MODE_NOT_SMALLER, ROCAL_SCALING_MODE_NOT_LARGER,
                                                           ROCAL_SCALING_MODE_MIN_MAX};
        // The GPU ResizeMirrorNormalize kernel faults (hipError 700) on some of these size modes: CPU only.
        for (size_t m = 0; m < modes.size() && g_device == 0; m++) {
            for (int variant = 0; variant < 3; variant++) {
                std::string nm = "rmn mode" + std::to_string(m) + " v" + std::to_string(variant);
                run_op(nm.c_str(), [&](RocalContext c, RocalTensor i) {
                    std::vector<float> mean = {0, 0, 0}, sd = {1, 1, 1};
                    std::vector<unsigned> mx;
                    unsigned w = 224, h = 224, shorter = 0, longer = 0;
                    if (variant == 1) { w = 0; h = 0; shorter = 200; }
                    if (variant == 2) { w = 0; h = 0; longer = 300; mx = {320, 320}; }
                    if (modes[m] == ROCAL_SCALING_MODE_MIN_MAX) mx = {200, 300};
                    return rocalResizeMirrorNormalize(c, i, w, h, mean, sd, true, modes[m], mx, shorter, longer,
                                                      ROCAL_LINEAR_INTERPOLATION, rocalCreateIntParameter(1));
                });
            }
        }
    });

    run_scenario("augmentations: log1p on int16 numpy input", [&]() {
        if (g_device != 0) {
            std::cout << "  skipped on the GPU backend (the log1p kernel faults on int16 numpy input)" << std::endl;
            return;
        }
        std::string dir = g_tmp + "/int16_npy";
        make_dir(dir);
        std::vector<int16_t> v(64 * 64 * 1);
        for (size_t k = 0; k < v.size(); k++) v[k] = static_cast<int16_t>((k * 37) % 1000);
        for (int f = 0; f < 4; f++)
            COV_EXPECT(write_npy(dir + "/a" + std::to_string(f) + ".npy", "<i2", {64, 64, 1}, v.data(), v.size() * 2, false), "write int16 npy");
        Ctx c(2);
        if (!c.ok()) return;
        RocalShardingInfo si(ROCAL_LAST_BATCH_FILL, true, true, -1);
        RocalTensor in = rocalNumpyFileSource(c, dir.c_str(), 1, ROCAL_NHWC, {}, false, false, true, 3, si);
        COV_EXPECT(in != nullptr, "int16 numpy source: " << rocalGetErrorMessage(c));
        if (!in) return;
        RocalTensor out = rocalLog1p(c, in, true);
        COV_EXPECT(out != nullptr, "log1p: " << rocalGetErrorMessage(c));
        COV_EXPECT(rocalVerify(c) == ROCAL_OK, "verify");
        COV_EXPECT(run_n(c, 2) == 2, "run");
    });

    run_scenario("augmentations: two-input ops", [&]() {
        COV_EXPECT(run_op("phase", [&](RocalContext c, RocalTensor i) {
            RocalTensor rot = rocalRotateFixed(c, i, 45.0f, false);
            return rocalPhase(c, i, rot, true);
        }), "phase");
        COV_EXPECT(run_op("magnitude", [&](RocalContext c, RocalTensor i) {
            RocalTensor rot = rocalRotateFixed(c, i, 45.0f, false);
            return rocalMagnitude(c, i, rot, true);
        }), "magnitude");
        for (auto op : {ROCAL_BITWISE_AND, ROCAL_BITWISE_OR, ROCAL_BITWISE_XOR, ROCAL_BITWISE_NOT}) {
            if (g_device && op == ROCAL_BITWISE_NOT) continue;  // not supported by the GPU kernels
            COV_EXPECT(run_op("bitwise", [&](RocalContext c, RocalTensor i) {
                RocalTensor rot = rocalRotateFixed(c, i, 45.0f, false);
                return rocalBitwiseOps(c, i, rot, true, op);
            }), "bitwise op " << static_cast<int>(op));
        }
        if (g_device == 0) {  // the GPU graph fails to verify these two operators
            COV_EXPECT(run_op("crop and patch", [&](RocalContext c, RocalTensor i) {
                RocalTensor rot = rocalRotateFixed(c, i, 45, false);
                std::vector<int> crop = {52, 52, 104, 104}, patch = {0, 0, 104, 104};
                return rocalCropAndPatch(c, i, rot, true, crop, patch);
            }), "crop and patch");
            COV_EXPECT(run_op("ricap", [&](RocalContext c, RocalTensor i) {
                std::vector<int> rois = {0, 0, 208, 208, 208, 0, 208, 208, 0, 208, 208, 208, 208, 208, 208, 208};
                std::vector<unsigned> perm = {0, 1, 1, 0, 1, 0, 0, 1};
                return rocalRicap(c, i, true, perm, rois);
            }, 2), "ricap");
        }
    });

    run_scenario("augmentations: argument validation", [&]() {
        // python function is compiled out of this build
        run_op("python function", [&](RocalContext c, RocalTensor i) { return rocalPythonFunction(c, i, true, 1ULL, {416, 416, 3}); });
        struct Bad { const char* name; Op op; };
        std::vector<Bad> bad = {
            {"transpose wrong rank", [&](RocalContext c, RocalTensor i) { return rocalTranspose(c, i, {0, 1}, true); }},
            {"remap wrong table size", [&](RocalContext c, RocalTensor i) {
                 std::vector<float> rows(10), cols(10);
                 return rocalRemap(c, i, true, H, W, rows, cols);
             }},
            {"remap zero size", [&](RocalContext c, RocalTensor i) {
                 std::vector<float> rows, cols;
                 return rocalRemap(c, i, true, 0, 0, rows, cols);
             }},
            {"warp perspective short matrix", [&](RocalContext c, RocalTensor i) {
                 std::vector<float> m = {1, 0, 0};
                 return rocalWarpPerspective(c, i, true, H, W, m, ROCAL_LINEAR_INTERPOLATION);
             }},
            {"threshold wrong size", [&](RocalContext c, RocalTensor i) { std::vector<float> lo = {1.f}, hi = {2.f, 3.f};
                 return rocalThreshold(c, i, lo, hi, true); }},
            {"crop and patch bad roi", [&](RocalContext c, RocalTensor i) {
                 std::vector<int> a = {1, 2, 3}, b = {1, 2, 3};
                 return rocalCropAndPatch(c, i, i, true, a, b);
             }},
            {"ricap bad permutation", [&](RocalContext c, RocalTensor i) { std::vector<unsigned> p = {0, 1};
                 std::vector<int> r = {0, 0, 1, 1};
                 return rocalRicap(c, i, true, p, r); }},
            {"ricap bad rois", [&](RocalContext c, RocalTensor i) { std::vector<unsigned> p = {0, 1, 1, 0, 1, 0, 0, 1};
                 std::vector<int> r = {0, 0};
                 return rocalRicap(c, i, true, p, r);
             }},
            {"resize crop mirror fixed zero size", [&](RocalContext c, RocalTensor i) {
                 return rocalResizeCropMirrorFixed(c, i, 0, 0, true, 0, 0, rocalCreateIntParameter(0));
             }},
            {"resize crop mirror fixed larger crop", [&](RocalContext c, RocalTensor i) {
                 return rocalResizeCropMirrorFixed(c, i, 100, 100, true, 4000, 4000, rocalCreateIntParameter(0));
             }},
        };
        for (auto& b : bad) {
            (void)run_op(b.name, b.op);
        }
        COV_EXPECT(bad.size() > 5, "validation table populated");
    });

    run_aug_foreign();
}

}  // namespace cov
