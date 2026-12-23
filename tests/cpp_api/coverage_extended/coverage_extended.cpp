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

#include "coverage_extended.h"
#include <csignal>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

extern "C" int __llvm_profile_write_file(void) __attribute__((weak));

namespace cov {

int g_failures = 0;
int g_checks = 0;
std::string g_data;
std::string g_tmp;
int g_device = 0;

void run_scenario(const char* name, const std::function<void()>& fn) {
    const char* only = std::getenv("COV_ONLY");  // debugging aid: run only scenarios whose name contains $COV_ONLY
    if (only && std::string(name).find(only) == std::string::npos) return;
    std::cout << "\n=== scenario: " << name << std::endl;
    int before = g_failures;
    try {
        fn();
    } catch (const std::exception& e) {
        ++g_failures;
        std::cout << "  scenario " << name << " threw: " << e.what() << std::endl;
    }
    std::cout << "=== " << name << (g_failures == before ? ": ok" : ": FAILED") << std::endl;
}

void known_defect(const char* id, const char* what, const std::function<bool()>& fn) {
    const char* only = std::getenv("COV_ONLY");
    if (only && std::string(id).find(only) == std::string::npos) return;
    std::cout << "\n=== known defect: " << id << std::endl;
    if (g_device != 0) {
        std::cout << "  not run on the GPU device (the case runs in a forked child, which is unsafe after HIP initialisation)" << std::endl;
        return;
    }
    std::cout.flush();
    std::fflush(nullptr);
    pid_t pid = fork();
    if (pid < 0) {
        ++g_failures;
        std::cout << "  fork failed for known-defect case " << id << std::endl;
        return;
    }
    if (pid == 0) {
        bool ok = false;
        try {
            ok = fn();
        } catch (...) {
        }
        std::cout.flush();
        std::fflush(nullptr);
        if (__llvm_profile_write_file) __llvm_profile_write_file();
        _exit(ok ? 0 : 1);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    ++g_checks;
    if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
        std::cout << "FIXED " << id << ": " << what << " no longer reproduces; make this a regular check" << std::endl;
        return;
    }
    std::string how = WIFSIGNALED(st) ? "crashed with signal " + std::to_string(WTERMSIG(st)) + " (" + strsignal(WTERMSIG(st)) + ")"
                                      : std::string("returned the wrong result");
    std::cout << "KNOWN " << id << ": " << what << " (" << how << ")" << std::endl;
    const char* strict = std::getenv("COV_STRICT");
    if (strict && std::atoi(strict) > 0) {
        ++g_failures;
        std::cout << "  EXPECT FAILED (COV_STRICT=1): known defect " << id << std::endl;
    }
}

int run_n(RocalContext h, int iters, bool touch_outputs) {
    int done = 0;
    for (int i = 0; i < iters; i++) {
        if (rocalRun(h) != 0) return -1;
        if (touch_outputs) {
            auto out = rocalGetOutputTensors(h);
            if (out == nullptr) return -1;
            for (size_t t = 0; t < out->size(); t++) {
                auto d = out->at(t)->dims();
                (void)d;
                (void)out->at(t)->buffer();
            }
        }
        done++;
    }
    return done;
}

int verify_and_run(RocalContext h, size_t batch, int max_iters, bool touch_outputs) {
    if (rocalVerify(h) != ROCAL_OK) {
        std::cout << "  rocalVerify failed: " << rocalGetErrorMessage(h) << std::endl;
        return -1;
    }
    int done = 0;
    while (done < max_iters && rocalGetRemainingImages(h) >= batch) {
        int r = run_n(h, 1, touch_outputs);
        if (r < 0) {
            std::cout << "  rocalRun failed: " << rocalGetErrorMessage(h) << std::endl;
            return -1;
        }
        done += r;
    }
    return done;
}

bool file_exists(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

bool make_dir(const std::string& p) {
    if (file_exists(p)) return true;
    return mkdir(p.c_str(), 0755) == 0;
}

bool write_npy_raw(const std::string& path, const std::string& header_dict, const void* data, size_t bytes,
                   int major, int minor, const char* magic) {
    std::string header = header_dict;
    // total length (10 byte preamble + header + '\n') must be a multiple of 16
    size_t total = 10 + header.size() + 1;
    size_t pad = (16 - total % 16) % 16;
    header.append(pad, ' ');
    header.push_back('\n');
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(magic, 6);
    f.put(static_cast<char>(major));
    f.put(static_cast<char>(minor));
    uint16_t len = static_cast<uint16_t>(header.size());
    f.write(reinterpret_cast<const char*>(&len), 2);
    f.write(header.data(), header.size());
    if (bytes) f.write(static_cast<const char*>(data), bytes);
    return f.good();
}

bool write_npy(const std::string& path, const std::string& descr, const std::vector<size_t>& shape,
               const void* data, size_t bytes, bool fortran_order) {
    std::string shp = "(";
    for (size_t i = 0; i < shape.size(); i++) {
        shp += std::to_string(shape[i]);
        if (shape.size() == 1) shp += ",";
        else if (i + 1 < shape.size()) shp += ", ";
    }
    shp += ")";
    std::string dict = "{'descr': '" + descr + "', 'fortran_order': " + (fortran_order ? "True" : "False") +
                       ", 'shape': " + shp + ", }";
    return write_npy_raw(path, dict, data, bytes);
}

}  // namespace cov

namespace cov {
void run_loaders();
void run_meta();
void run_aug();
void run_pipeline();
void run_errors();
void run_voxel();
}  // namespace cov

// Usage: rocal_coverage_extended <group> <device 0|1> <rocal_data root>
//   groups: loaders meta aug pipeline errors voxel all
int main(int argc, const char** argv) {
    std::string group = argc > 1 ? argv[1] : "all";
    cov::g_device = argc > 2 ? atoi(argv[2]) : 0;
    cov::g_data = argc > 3 ? argv[3] : "";
    if (cov::g_data.empty() && std::getenv("ROCAL_DATA_PATH"))
        cov::g_data = std::string(std::getenv("ROCAL_DATA_PATH")) + "/rocal_data";
    if (!cov::g_data.empty() && cov::g_data.back() == '/') cov::g_data.pop_back();
    cov::g_tmp = "cov_tmp_" + group + "_dev" + std::to_string(cov::g_device);
    cov::make_dir(cov::g_tmp);
    std::cout << "rocal_coverage_extended group=" << group << " device=" << cov::g_device << " data=" << cov::g_data << std::endl;

    static const char* kSections[] = {"loaders", "meta", "aug", "pipeline", "errors", "voxel"};
    bool all = group == "all";
    bool known = all;
    for (const char* s : kSections) known = known || group == s;
    if (!known) {  // an unknown section must not turn into a run of nothing that passes
        std::cerr << "rocal_coverage_extended: unknown section '" << group << "'" << std::endl;
        return 2;
    }
    if (all || group == "loaders") cov::run_loaders();
    if (all || group == "meta") cov::run_meta();
    if (all || group == "aug") cov::run_aug();
    if (all || group == "pipeline") cov::run_pipeline();
    if (all || group == "errors") cov::run_errors();
    if (all || group == "voxel") cov::run_voxel();

    std::cout << "\nrocal_coverage_extended " << group << ": " << cov::g_checks << " checks, " << cov::g_failures
              << " failures" << std::endl;
    if (cov::g_failures == 0) std::cout << "PASSED" << std::endl;
    int rc = cov::g_failures == 0 ? 0 : 1;
    if (cov::g_device != 0) {
        // Teardown of several GPU contexts in one process can hang inside the runtime; flush the
        // coverage profile explicitly and leave without running static destructors.
        if (__llvm_profile_write_file) __llvm_profile_write_file();
        std::cout.flush();
        _exit(rc);
    }
    return rc;
}
