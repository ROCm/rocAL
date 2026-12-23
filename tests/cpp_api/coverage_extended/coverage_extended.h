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

// Shared helpers for the rocal_coverage_extended driver (public rocAL C API only).
#ifndef ROCAL_COV_COMMON_H
#define ROCAL_COV_COMMON_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "rocal_api.h"
#include "rocal_api_augmentation.h"
#include "rocal_api_data_loaders.h"
#include "rocal_api_data_transfer.h"
#include "rocal_api_info.h"
#include "rocal_api_meta_data.h"
#include "rocal_api_parameters.h"
#include "rocal_api_types.h"

namespace cov {

// ---- global result accounting ------------------------------------------------------------
extern int g_failures;
extern int g_checks;
extern std::string g_data;   // <data root>   (.../rocal_data)
extern std::string g_tmp;    // writable scratch directory for generated inputs
extern int g_device;         // 0 = CPU, 1 = GPU (only HIP builds)

#define COV_EXPECT(cond, msg)                                                            \
    do {                                                                                 \
        ++cov::g_checks;                                                                 \
        if (!(cond)) {                                                                   \
            ++cov::g_failures;                                                           \
            std::cout << "  EXPECT FAILED (" << __FILE__ << ":" << __LINE__ << "): "     \
                      << msg << std::endl;                                               \
        }                                                                                \
    } while (0)

// Passes when `stmt` throws (the call is expected to be rejected), either by exception or by `failed_expr`.
#define COV_EXPECT_REJECTED(stmt, msg)                                                   \
    do {                                                                                 \
        ++cov::g_checks;                                                                 \
        bool _rejected = false;                                                          \
        try {                                                                            \
            stmt;                                                                        \
        } catch (const std::exception& _e) {                                             \
            _rejected = true;                                                            \
        }                                                                                \
        if (!_rejected) {                                                                \
            ++cov::g_failures;                                                           \
            std::cout << "  EXPECTED REJECTION (" << __FILE__ << ":" << __LINE__ << "): " \
                      << msg << std::endl;                                               \
        }                                                                                \
    } while (0)

// Runs a scenario and logs its name; scenarios report problems with COV_EXPECT.
void run_scenario(const char* name, const std::function<void()>& fn);

// A case that exposes a known library defect. It runs in a forked child, so a crash cannot take the run down.
// `fn` returns true when the library behaved correctly. The outcome is printed as
//   KNOWN <id>: <what> (...)   the defect is still there; the run stays green
//   FIXED <id>: ...            the defect is gone: turn the case into a regular check
// COV_STRICT=1 counts every KNOWN case as a failure. Call it at the start of a section, before the parent has
// created any rocAL context, and only on the CPU device (forking after HIP initialisation is unsafe).
void known_defect(const char* id, const char* what, const std::function<bool()>& fn);

inline RocalProcessMode proc_mode() {
    return g_device ? ROCAL_PROCESS_GPU : ROCAL_PROCESS_CPU;
}

// RAII wrapper around a rocAL context
struct Ctx {
    RocalContext h = nullptr;
    size_t batch;
    explicit Ctx(size_t batch_size = 2, size_t threads = 1, size_t queue = 3,
                 RocalTensorOutputType out_type = ROCAL_FP32, bool checkpointing = false)
        : batch(batch_size) {
        h = rocalCreate(batch_size, proc_mode(), 0, threads, queue, out_type, checkpointing);
        if (rocalGetStatus(h) != ROCAL_OK) {
            std::cout << "  rocalCreate failed: " << rocalGetErrorMessage(h) << std::endl;
            h = nullptr;
        }
    }
    ~Ctx() {
        if (h) rocalRelease(h);
    }
    operator RocalContext() const { return h; }
    bool ok() const { return h != nullptr && rocalGetStatus(h) == ROCAL_OK; }
    Ctx(const Ctx&) = delete;
    Ctx& operator=(const Ctx&) = delete;
};

// Verify + run until the loaders run dry (or max_iters batches). Returns number of batches produced, -1 on failure.
int verify_and_run(RocalContext h, size_t batch, int max_iters = 64, bool touch_outputs = true);

// Run `iters` extra iterations on a pipeline that was created with loop=true.
int run_n(RocalContext h, int iters, bool touch_outputs = true);

bool file_exists(const std::string& p);
bool make_dir(const std::string& p);

// ---- numpy file generation ---------------------------------------------------------------
// Writes a (version 1.0) .npy file with an arbitrary header dictionary text.
bool write_npy_raw(const std::string& path, const std::string& header_dict, const void* data, size_t bytes,
                   int major = 1, int minor = 0, const char* magic = "\x93NUMPY");
// Writes a well formed .npy file.
bool write_npy(const std::string& path, const std::string& descr, const std::vector<size_t>& shape,
               const void* data, size_t bytes, bool fortran_order = false);

}  // namespace cov

#endif
