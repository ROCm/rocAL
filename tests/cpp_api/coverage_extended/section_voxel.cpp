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

// Scenarios for the 3D / volumetric API: numpy reader, RandomObjectBbox, ROIRandomCrop, SliceFixed.
// RandomObjectBbox::update() is only invoked by the multi-loader output routine, so every pipeline
// below has two numpy loaders.
#include <algorithm>
#include <random>
#include "coverage_extended.h"

namespace cov {

namespace {

template <typename T>
void fill_blob(std::vector<T>& vol, size_t D, size_t H, size_t W, size_t z0, size_t z1, size_t y0, size_t y1,
               size_t x0, size_t x1, T label) {
    for (size_t z = z0; z < z1 && z < D; z++)
        for (size_t y = y0; y < y1 && y < H; y++)
            for (size_t x = x0; x < x1 && x < W; x++) vol[(z * H + y) * W + x] = label;
}

// writes `count` label volumes of shape (1, D, H, W) into dir
template <typename T>
bool make_label_volumes(const std::string& dir, const std::string& descr, int count, size_t D, size_t H, size_t W,
                        bool with_empty) {
    if (!make_dir(dir)) return false;
    for (int i = 0; i < count; i++) {
        std::vector<T> vol(D * H * W, 0);
        bool empty = with_empty && (i % 4 == 3);
        if (!empty) {
            fill_blob<T>(vol, D, H, W, 1, 4, 1, 4, 1, 4, 1);                      // small object
            fill_blob<T>(vol, D, H, W, 8, 16, 6, 18, 5, 20, 2);                   // large object
            fill_blob<T>(vol, D, H, W, 16, 20, 10, 14, 10, 14, 3);                // touches the large one (face)
            fill_blob<T>(vol, D, H, W, D - 3, D, H - 3, H, W - 3, W, 1);          // object on the border
            vol[(0 * H + (H - 1)) * W + 0] = 2;                                   // single isolated voxel
            vol[(2 * H + 20) * W + 2] = 4;                                        // diagonal neighbours
            vol[(3 * H + 21) * W + 3] = 4;
            if (i % 2) fill_blob<T>(vol, D, H, W, 10, 11, 0, H, 0, 1, 5);         // thin line object
        }
        std::string name = dir + "/case_" + std::to_string(100 + i) + ".npy";
        if (!write_npy(name, descr, {1, D, H, W}, vol.data(), vol.size() * sizeof(T))) return false;
    }
    return true;
}

struct VoxelCfg {
    const char* dir;
    const char* format;
    int k_largest;
    float fg_prob;
    bool cache;
    size_t threads;
    bool crop;
};

void run_voxel_pipeline(const VoxelCfg& cfg, const std::string& second_dir, size_t batch = 4, int iters = 4) {
    Ctx c(batch, cfg.threads);
    COV_EXPECT(c.ok(), "create context");
    if (!c.ok()) return;
    RocalShardingInfo si(ROCAL_LAST_BATCH_FILL, true, true, -1);
    bool labels_are_output = !(cfg.crop && std::string(cfg.format) == "start_end");
    RocalTensor input = rocalNumpyFileSource(c, cfg.dir, 1, ROCAL_NCDHW, {}, labels_are_output, false, true, 3, si);
    COV_EXPECT(input != nullptr, "numpy source: " << rocalGetErrorMessage(c));
    if (!input) return;
    // second loader forces MasterGraph::output_routine_multiple_loaders
    RocalTensor second = rocalNumpyFileSource(c, second_dir.c_str(), 1, ROCAL_NCDHW, {}, true, true, true, 5, si);
    COV_EXPECT(second != nullptr, "second numpy source: " << rocalGetErrorMessage(c));
    auto bbox = rocalRandomObjectBbox(c, input, cfg.format, cfg.k_largest, cfg.fg_prob, cfg.cache);
    COV_EXPECT(bbox != nullptr, "random object bbox: " << rocalGetErrorMessage(c));
    if (!bbox) return;
    if (cfg.crop && std::string(cfg.format) == "start_end") {
        std::vector<int> crop_shape = {1, 8, 8, 8};
        RocalTensor anchor = rocalROIRandomCrop(c, input, bbox->at(0), bbox->at(1), crop_shape);
        COV_EXPECT(anchor != nullptr, "roi random crop: " << rocalGetErrorMessage(c));
        if (!anchor) return;
        std::vector<float> fill = {0.0f};
        RocalTensor sliced = rocalSliceFixed(c, input, true, anchor, {1, 8, 8, 8}, fill, ROCAL_PAD, ROCAL_UINT8);
        COV_EXPECT(sliced != nullptr, "slice fixed: " << rocalGetErrorMessage(c));
    } else {
        // nothing else consumes the labels: they are the pipeline output (set below)
    }
    if (rocalGetStatus(c) != ROCAL_OK) return;
    int r = -1;
    if (rocalVerify(c) == ROCAL_OK) r = run_n(c, iters);
    COV_EXPECT(r == iters, "run " << iters << " iterations, got " << r << " " << rocalGetErrorMessage(c));
}

}  // namespace

namespace {

// Builds a source -> (output) pipeline over `dir`; returns number of batches produced (-1: could not build/run).
int numpy_pipeline(const std::string& dir, RocalTensorLayout layout, const std::vector<std::string>& files,
                   bool shuffle, bool loop, RocalShardingInfo si, int shard_id = -1, int shard_count = 1,
                   size_t batch = 2, int max_iters = 8, bool single = false) {
    Ctx c(batch);
    if (!c.ok()) return -1;
    RocalTensor t = nullptr;
    if (single)
        t = rocalNumpyFileSourceSingleShard(c, dir.c_str(), layout, files, true, shuffle, loop, shard_id, shard_count, 11, si);
    else
        t = rocalNumpyFileSource(c, dir.c_str(), shard_count, layout, files, true, shuffle, loop, 11, si);
    if (!t) return -1;
    if (rocalVerify(c) != ROCAL_OK) return -1;
    int n = 0;
    while (n < max_iters && (loop || rocalGetRemainingImages(c) >= 1)) {
        if (rocalRun(c) != 0) return n ? n : -1;
        auto out = rocalGetOutputTensors(c);
        if (out == nullptr) break;
        n++;
    }
    return n;
}

template <typename T>
void write_typed(const std::string& dir, const char* descr, const std::vector<size_t>& shape, int count,
                 bool fortran = false) {
    make_dir(dir);
    size_t n = 1;
    for (auto d : shape) n *= d;
    for (int i = 0; i < count; i++) {
        std::vector<T> data(n);
        for (size_t k = 0; k < n; k++) data[k] = static_cast<T>((k + i) % 100);
        write_npy(dir + "/f" + std::to_string(i) + ".npy", descr, shape, data.data(), n * sizeof(T), fortran);
    }
}

}  // namespace

void run_numpy() {
    RocalShardingInfo fill(ROCAL_LAST_BATCH_FILL, true, true, -1);
    RocalShardingInfo fill_nopad(ROCAL_LAST_BATCH_FILL, false, false, -1);
    RocalShardingInfo drop(ROCAL_LAST_BATCH_DROP, false, true, -1);
    RocalShardingInfo partial(ROCAL_LAST_BATCH_PARTIAL, false, true, -1);
    RocalShardingInfo sized(ROCAL_LAST_BATCH_FILL, true, true, 5);

    // --- supported element types, ranks and storage order -----------------------------------
    struct Dt { const char* name; const char* descr; };
    run_scenario("numpy dtypes u1 i1 i2 i4 u4 f4", [&]() {
        write_typed<uint8_t>(g_tmp + "/np_u1", "|u1", {6, 10}, 5);
        write_typed<int8_t>(g_tmp + "/np_i1", "|i1", {6, 10}, 5);
        write_typed<int16_t>(g_tmp + "/np_i2", "<i2", {6, 10}, 5);
        write_typed<int32_t>(g_tmp + "/np_i4", "<i4", {6, 10}, 5);
        write_typed<uint32_t>(g_tmp + "/np_u4", "<u4", {6, 10}, 5);
        write_typed<float>(g_tmp + "/np_f4", "<f4", {6, 10}, 5);
        for (const char* d : {"np_u1", "np_i1", "np_i2", "np_i4", "np_u4", "np_f4"}) {
            int n = numpy_pipeline(g_tmp + "/" + d, ROCAL_NHW, {}, false, false, fill);
            if (std::string(d) != "np_i1")  // int8 tensors are rejected by the tensor layer
                COV_EXPECT(n > 0, d << " produced " << n << " batches");
        }
    });
    run_scenario("numpy ranks / fortran order / mixed shapes", [&]() {
        write_typed<float>(g_tmp + "/np_r1", "<f4", {20}, 4);
        write_typed<float>(g_tmp + "/np_r3", "<f4", {3, 5, 7}, 4);
        write_typed<float>(g_tmp + "/np_r4", "<f4", {2, 3, 5, 7}, 4);
        write_typed<float>(g_tmp + "/np_fo", "<f4", {4, 6}, 4, true);
        // nested directories + non-npy entries
        write_typed<float>(g_tmp + "/np_nested/a", "<f4", {4, 6}, 3);
        write_typed<float>(g_tmp + "/np_nested/b", "<f4", {4, 6}, 3);
        for (const char* d : {"np_r1", "np_r3", "np_r4", "np_fo", "np_nested"}) {
            int n = numpy_pipeline(g_tmp + "/" + d, ROCAL_NONE, {}, false, false, fill);
            if (std::string(d) != "np_nested")  // directory-of-directories is not accepted by the evaluator
                COV_EXPECT(n > 0, d << " produced " << n << " batches");
        }
        // mixed shapes inside one directory
        make_dir(g_tmp + "/np_mixed");
        for (int i = 0; i < 4; i++) {
            std::vector<float> v((4 + i) * (5 + 2 * i), 1.0f);
            write_npy(g_tmp + "/np_mixed/m" + std::to_string(i) + ".npy", "<f4", {size_t(4 + i), size_t(5 + 2 * i)}, v.data(), v.size() * 4);
        }
        COV_EXPECT(numpy_pipeline(g_tmp + "/np_mixed", ROCAL_NHW, {}, true, false, fill) > 0, "mixed shapes");
    });

    // --- sharding / batch policies, shuffle, loop, explicit file list, single shard ----------
    run_scenario("numpy policies", [&]() {
        std::string d = g_tmp + "/np_f4";
        for (auto* si : {&fill, &fill_nopad, &drop, &partial, &sized}) {
            COV_EXPECT(numpy_pipeline(d, ROCAL_NHW, {}, true, false, *si, -1, 1, 2) >= 0, "policy variant");
            COV_EXPECT(numpy_pipeline(d, ROCAL_NHW, {}, false, true, *si, -1, 2, 3, 6) > 0, "loop variant");
        }
        COV_EXPECT(numpy_pipeline(d, ROCAL_NHW, {"f0.npy", "f2.npy", "f4.npy", "notes.txt", "nothere.npy"}, false, false, fill) > 0, "explicit file list");
        for (int shard = 0; shard < 2; shard++) {
            int n = numpy_pipeline(d, ROCAL_NHW, {}, shard == 1, shard == 0, shard == 0 ? fill : drop, shard, 2, 2, 5, true);
            if (shard == 0) COV_EXPECT(n > 0, "single shard " << shard);
        }
        COV_EXPECT(numpy_pipeline(d, ROCAL_NHW, {"f1.npy", "f3.npy"}, true, false, partial, 0, 1, 2, 5, true) > 0, "single shard + files");
        COV_EXPECT(numpy_pipeline(d, ROCAL_NHW, {}, false, false, fill, 2, 2, 2, 5, true) < 0, "shard_id >= shard_count must fail");
        COV_EXPECT(numpy_pipeline(d, ROCAL_NHW, {}, false, false, fill, 0, 0, 2, 5, true) < 0, "shard_count 0 must fail");
    });

    // --- malformed files -----------------------------------------------------------------------
    run_scenario("numpy malformed files", [&]() {
        float payload[64] = {0};
        auto bad = [&](const char* name, const std::string& dict, int major = 1, int minor = 0, const char* magic = "\x93NUMPY") {
            std::string d = g_tmp + "/np_bad_" + name;
            make_dir(d);
            write_npy_raw(d + "/bad.npy", dict, payload, sizeof(payload), major, minor, magic);
            std::cout << "  malformed: " << name << std::endl;
            int n = numpy_pipeline(d, ROCAL_NONE, {}, false, false, fill, -1, 1, 1, 3);
            (void)n;  // the loader may reject the file at creation or while running; it must not crash/hang
        };
        const std::string shp = ", 'fortran_order': False, 'shape': (4, 4), }";
        bad("bigendian", "{'descr': '>f4'" + shp);
        bad("unsupported_dtype", "{'descr': '<f8'" + shp);
        bad("complex_dtype", "{'descr': '<c8'" + shp);
        bad("version2", "{'descr': '<f4'" + shp, 2, 0);
        bad("magic", "{'descr': '<f4'" + shp, 1, 0, "\x93NUMPX");
        bad("no_brace", "'descr': '<f4'" + shp);
        bad("missing_descr_quote", "{descr: '<f4'" + shp);
        bad("bad_fortran", "{'descr': '<f4', 'fortran_order': Maybe, 'shape': (4, 4), }");
        bad("fortran_true_shape", "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 8), }");
        bad("shape_nan", "{'descr': '<f4', 'fortran_order': False, 'shape': (a, 4), }");
        bad("shape_no_comma", "{'descr': '<f4', 'fortran_order': False, 'shape': (4 4), }");
        bad("shape_scalar", "{'descr': '<f4', 'fortran_order': False, 'shape': (), }");
        bad("shape_missing_paren", "{'descr': '<f4', 'fortran_order': False, 'shape': 4, }");
        bad("no_comma_after_descr", "{'descr': '<f4' 'fortran_order': False, 'shape': (4, 4), }");
        bad("escaped_descr", "{'descr': '<f\\'4', 'fortran_order': False, 'shape': (4, 4), }");
        bad("unterminated_descr", "{'descr': '<f4");
        // header_len not a multiple of 16, truncated header and truncated payload
        std::string d = g_tmp + "/np_bad_hdrlen";
        make_dir(d);
        {
            std::ofstream f(d + "/bad.npy", std::ios::binary);
            f.write("\x93NUMPY\x01\x00", 8);
            uint16_t len = 21;
            f.write(reinterpret_cast<char*>(&len), 2);
            std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (4, 4), }";
            f.write(h.c_str(), 21);
        }
        numpy_pipeline(d, ROCAL_NONE, {}, false, false, fill, -1, 1, 1, 3);
        d = g_tmp + "/np_bad_trunc_header";
        make_dir(d);
        {
            std::ofstream f(d + "/bad.npy", std::ios::binary);
            f.write("\x93NUMPY\x01\x00", 8);
            uint16_t len = 118;
            f.write(reinterpret_cast<char*>(&len), 2);
            f.write("{'descr'", 8);
        }
        numpy_pipeline(d, ROCAL_NONE, {}, false, false, fill, -1, 1, 1, 3);
        d = g_tmp + "/np_bad_short_file";
        make_dir(d);
        {
            std::ofstream f(d + "/bad.npy", std::ios::binary);
            f.write("\x93NUM", 5);
        }
        numpy_pipeline(d, ROCAL_NONE, {}, false, false, fill, -1, 1, 1, 3);
        d = g_tmp + "/np_trunc_payload";
        make_dir(d);
        write_npy_raw(d + "/t.npy", "{'descr': '<f4', 'fortran_order': False, 'shape': (64, 64), }", payload, sizeof(payload));
        numpy_pipeline(d, ROCAL_NONE, {}, false, false, fill, -1, 1, 1, 3);
        // directories without any .npy files and a missing directory
        make_dir(g_tmp + "/np_empty");
        numpy_pipeline(g_tmp + "/np_empty", ROCAL_NONE, {}, false, false, fill);
        numpy_pipeline(g_tmp + "/does_not_exist", ROCAL_NONE, {}, false, false, fill);
        numpy_pipeline(g_tmp + "/np_f4", ROCAL_NONE, {g_tmp + "/np_f4/missing.npy"}, false, false, fill);
    });
}

void run_voxel() {
    run_numpy();
    const std::string u8 = g_tmp + "/labels_u8";
    const std::string i32 = g_tmp + "/labels_i32";
    const std::string small = g_tmp + "/labels_small";
    COV_EXPECT(make_label_volumes<uint8_t>(u8, "|u1", 8, 24, 28, 32, true), "write u8 volumes");
    COV_EXPECT(make_label_volumes<int32_t>(i32, "<i4", 8, 24, 28, 32, true), "write i32 volumes");
    COV_EXPECT(make_label_volumes<uint8_t>(small, "|u1", 8, 6, 8, 8, false), "write small volumes");
    const std::string vox = g_data + "/voxel_numpy";

    struct Case { const char* name; VoxelCfg cfg; };
    std::vector<Case> cases = {
        {"u8 start_end k=2 fg=0.5 crop", {u8.c_str(), "start_end", 2, 0.5f, false, 4, true}},
        {"u8 anchor_shape all fg=1 cached", {u8.c_str(), "anchor_shape", -1, 1.0f, true, 1, false}},
        {"u8 box k=1 fg=1", {u8.c_str(), "box", 1, 1.0f, false, 2, false}},
        {"u8 start_end fg=0 (background)", {u8.c_str(), "start_end", -1, 0.0f, false, 2, true}},
        {"i32 start_end k=3 fg=0.7 crop", {i32.c_str(), "start_end", 3, 0.7f, false, 3, true}},
        {"i32 box all fg=1 cached", {i32.c_str(), "box", -1, 1.0f, true, 1, false}},
        {"i32 anchor_shape k=1 fg=0.3", {i32.c_str(), "anchor_shape", 1, 0.3f, false, 4, false}},
        {"small volumes start_end crop", {small.c_str(), "start_end", -1, 1.0f, false, 2, true}},
        {"voxel_numpy start_end k=2 crop", {vox.c_str(), "start_end", 2, 0.4f, false, 2, true}},
        {"voxel_numpy anchor_shape cached", {vox.c_str(), "anchor_shape", -1, 1.0f, true, 2, false}},
    };
    for (auto& cs : cases)
        run_scenario(cs.name, [&]() { run_voxel_pipeline(cs.cfg, u8); });

    // cache_objects: iterate over the data set more than 1024 times is not practical; the cache
    // is exercised by repeating the same files, so run with many iterations
    run_scenario("cache hits (repeat iterations)", [&]() {
        VoxelCfg cfg = {u8.c_str(), "anchor_shape", -1, 1.0f, true, 2, false};
        run_voxel_pipeline(cfg, u8, 4, 24);
    });

    // invalid RandomObjectBbox usage
    run_scenario("random object bbox invalid format / dims", [&]() {
        Ctx c(2);
        if (!c.ok()) return;
        RocalShardingInfo si(ROCAL_LAST_BATCH_FILL, true, true, -1);
        RocalTensor input = rocalNumpyFileSource(c, u8.c_str(), 1, ROCAL_NCDHW, {}, false, false, true, 3, si);
        COV_EXPECT(input != nullptr, "numpy source");
        COV_EXPECT_REJECTED(rocalRandomObjectBbox(c, input, "bogus_format", -1, 1.0f, false), "invalid output_format must fail");
    });
    run_scenario("random object bbox on non-4D input", [&]() {
        Ctx c(2);
        if (!c.ok()) return;
        std::string img = g_data + "/numpy/";
        RocalShardingInfo si(ROCAL_LAST_BATCH_FILL, true, true, -1);
        RocalTensor input = rocalNumpyFileSource(c, img.c_str(), 1, ROCAL_NHWC, {}, false, false, true, 3, si);
        if (!input) return;
        COV_EXPECT_REJECTED(rocalRandomObjectBbox(c, input, "start_end", -1, 1.0f, false), "3D numpy input must be rejected by RandomObjectBbox");
    });
    run_scenario("roi random crop twice", [&]() {
        Ctx c(2);
        if (!c.ok()) return;
        RocalShardingInfo si(ROCAL_LAST_BATCH_FILL, true, true, -1);
        RocalTensor input = rocalNumpyFileSource(c, u8.c_str(), 1, ROCAL_NCDHW, {}, false, false, true, 3, si);
        if (!input) return;
        auto bbox = rocalRandomObjectBbox(c, input, "start_end", -1, 1.0f, false);
        if (!bbox) return;
        std::vector<int> shape = {1, 8, 8, 8};
        auto a1 = rocalROIRandomCrop(c, input, bbox->at(0), bbox->at(1), shape);
        COV_EXPECT(a1 != nullptr, "first roi crop");
        COV_EXPECT_REJECTED(rocalROIRandomCrop(c, input, bbox->at(0), bbox->at(1), shape), "second roi random crop must fail");
    });
}

}  // namespace cov
