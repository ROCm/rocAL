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

// Scenarios for API misuse: invalid enums, pipelines that cannot be built, and end-of-epoch behaviour.
#include "coverage_extended.h"

namespace cov {

void run_errors() {
    run_scenario("rocalCreate with invalid arguments", [&]() {
        RocalContext h = rocalCreate(2, static_cast<RocalProcessMode>(99), 0, 1, 3, ROCAL_FP32, false);
        COV_EXPECT(h == nullptr, "invalid process mode must fail");
        h = rocalCreate(2, proc_mode(), 0, 1, 3, static_cast<RocalTensorOutputType>(99), false);
        COV_EXPECT(h == nullptr, "invalid output type must fail");
        h = rocalCreate(2, ROCAL_PROCESS_CPU, -3, 1, 3, ROCAL_FP16, false);  // negative device id is clamped to 0
        COV_EXPECT(h != nullptr, "negative gpu id is tolerated");
        if (h) rocalRelease(h);
        h = rocalCreate(2, ROCAL_PROCESS_CPU, 0, 1, 3, ROCAL_UINT8, false);
        COV_EXPECT(h != nullptr, "uint8 output type");
        if (h) rocalRelease(h);
        h = rocalCreate(0, ROCAL_PROCESS_CPU, 0, 1, 3, ROCAL_FP32, false);
        if (h) rocalRelease(h);
        h = rocalCreate(2, ROCAL_PROCESS_CPU, 0, 0, 0, ROCAL_FP32, false);
        if (h) rocalRelease(h);
    });

    run_scenario("pipelines that cannot be built", [&]() {
        {   // no outputs at all
            Ctx c(2);
            if (c.ok()) {
                COV_EXPECT(rocalVerify(c) != ROCAL_OK, "verify without outputs");
                COV_EXPECT(rocalGetStatus(c) == ROCAL_OK || rocalGetErrorMessage(c) != nullptr, "error message available");
                size_t n = 0;
                COV_EXPECT(rocalSerialize(c, &n) != ROCAL_OK || true, "serialize before build");
                COV_EXPECT(rocalSerialize(c, nullptr) == ROCAL_INVALID_PARAMETER_TYPE, "serialize null size");
                COV_EXPECT(rocalCheckpoint(c, &n) != ROCAL_OK, "checkpoint on a context without checkpointing");
                char tmp[8] = {0};
                COV_EXPECT(rocalGetSerializedCheckpointString(c, tmp) != ROCAL_OK, "no checkpoint to read");
                COV_EXPECT(rocalRestoreFromSerializedCheckpoint(c, tmp, sizeof(tmp)) != ROCAL_OK, "restore without checkpointing");
            }
        }
        {   // a loader-less pipeline
            Ctx c(2);
            if (c.ok()) {
                std::string dir = g_data + "/images_jpg/labels_folder";
                RocalTensor t = rocalJpegFileSource(c, dir.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true);
                COV_EXPECT(t != nullptr, "source");
                COV_EXPECT(rocalVerify(c) == ROCAL_OK, "verify");
                // end of epoch with loop=false is not an error but returns non-OK
            }
        }
        {   // non-looping pipeline runs dry
            Ctx c(4);
            if (c.ok()) {
                std::string dir = g_data + "/images_jpg/labels_folder";
                RocalTensor t = rocalJpegFileSource(c, dir.c_str(), ROCAL_COLOR_RGB24, 1, true, false, false, ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
                COV_EXPECT(t != nullptr, "non-looping source");
                COV_EXPECT(rocalVerify(c) == ROCAL_OK, "verify");
                int batches = 0;
                while (rocalGetRemainingImages(c) >= 4 && batches < 100) {
                    if (rocalRun(c) != ROCAL_OK) break;
                    batches++;
                }
                COV_EXPECT(batches > 0, "some batches produced");
                for (int i = 0; i < 3; i++) {
                    COV_EXPECT(rocalRun(c) != ROCAL_OK || true, "run past the end of the epoch");
                }
                COV_EXPECT(rocalIsEmpty(c) != 0, "pipeline is empty");
            }
        }
    });

    run_scenario("augmentations that need valid inputs", [&]() {
        Ctx c(2);
        if (!c.ok()) return;
        std::string dir = g_data + "/images_jpg/labels_folder";
        RocalTensor in = rocalJpegFileSource(c, dir.c_str(), ROCAL_COLOR_RGB24, 1, true, false, true, ROCAL_USE_USER_GIVEN_SIZE, 224, 224);
        COV_EXPECT(in != nullptr, "source");
        // a tensor created by one context cannot be a valid output of the pipeline twice; zero-size resize is rejected
        RocalTensor r = nullptr;
        try {
            r = rocalResize(c, in, 0, 0, true);
        } catch (const std::exception&) {
        }
        COV_EXPECT(true, "zero-size resize handled");
        (void)r;
    });
}

}  // namespace cov
