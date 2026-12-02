/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Ported from RPP's utilities/test/src/framework/backend_memory.hpp, trimmed to this slice's one
// buffer shape (dense uint8 NHWC). CallRpp (tensor_setup.hpp) needs this for the HIP half of the
// grid: rppt_* with RPP_HIP_BACKEND expects device pointers and an RppHandle bound to a HIP
// stream, whereas the DecodeFixture/RunOp host staging buffers it compares against are plain
// host memory. The HIP-only members compile out entirely when HIP was not found at configure
// time (ROCAL_CPP_TEST_HIP_AVAILABLE), so this header is safe to include unconditionally.

#ifndef ROCAL_TEST_BACKEND_MEMORY_H
#define ROCAL_TEST_BACKEND_MEMORY_H

#include <rpp/rpp.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
#include <hip/hip_runtime.h>
#endif

namespace rocaltest {

// RAII around rppCreate/rppDestroy. On HIP, creates its own stream (rather than reusing one from
// rocAL, which this slice's RunOp side never exposes) and synchronizes it before any D2H
// readback (rppt_* on HIP is asynchronous on that stream).
class RppHandle {
   public:
    RppHandle(RppBackend backend, std::size_t batchSize) : backend_(backend) {
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
        if (backend_ == RPP_HIP_BACKEND) {
            if (hipStreamCreate(&stream_) != hipSuccess)
                throw std::runtime_error("hipStreamCreate failed");
            if (rppCreate(&handle_, batchSize, 0, stream_, backend_) != rppStatusSuccess)
                throw std::runtime_error("rppCreate (HIP) failed");
            return;
        }
#endif
        if (rppCreate(&handle_, batchSize, /*numThreads=*/0, /*stream=*/nullptr, backend_) !=
            rppStatusSuccess)
            throw std::runtime_error("rppCreate (HOST) failed");
    }

    ~RppHandle() {
        if (handle_ != nullptr) rppDestroy(handle_, backend_);
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
        if (stream_ != nullptr) (void)hipStreamDestroy(stream_);
#endif
    }

    RppHandle(const RppHandle&) = delete;
    RppHandle& operator=(const RppHandle&) = delete;

    rppHandle_t handle() const { return handle_; }

    void synchronize() const {
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
        if (backend_ == RPP_HIP_BACKEND) (void)hipStreamSynchronize(stream_);
#endif
    }

   private:
    RppBackend backend_;
    rppHandle_t handle_ = nullptr;
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
    hipStream_t stream_ = nullptr;
#endif
};

// A host-allocated byte buffer, trivial on HOST (plain new[]) and allocated as pinned memory on
// HIP so the H2D/D2H copies CallRpp does around the kernel call are fast. Always addressable
// from the CPU; use DeviceTensor for the buffer the kernel itself actually reads/writes on HIP.
class PinnedArray {
   public:
    explicit PinnedArray(std::size_t bytes) : bytes_(bytes) {
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
        if (hipHostMalloc(&data_, bytes_) == hipSuccess) return;
#endif
        data_ = std::malloc(bytes_);
        if (data_ == nullptr && bytes_ > 0) throw std::bad_alloc();
    }

    ~PinnedArray() {
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
        if (pinned_) {
            (void)hipHostFree(data_);
            return;
        }
#endif
        std::free(data_);
    }

    PinnedArray(const PinnedArray&) = delete;
    PinnedArray& operator=(const PinnedArray&) = delete;

    std::uint8_t* data() { return static_cast<std::uint8_t*>(data_); }
    const std::uint8_t* data() const { return static_cast<const std::uint8_t*>(data_); }
    std::size_t bytes() const { return bytes_; }

   private:
    void* data_ = nullptr;
    std::size_t bytes_ = 0;
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
    bool pinned_ = true;
#endif
};

#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE

// A device-side buffer (hipMalloc), with copy helpers to/from a host pointer of the same size.
// Compiles out entirely on a HOST-only build; callers must guard construction with
// `cfg.backend == RPP_HIP_BACKEND` the same way the rest of this slice's grid does.
class DeviceTensor {
   public:
    explicit DeviceTensor(std::size_t bytes) : bytes_(bytes) {
        if (hipMalloc(&data_, bytes_) != hipSuccess)
            throw std::runtime_error("hipMalloc failed");
    }

    ~DeviceTensor() {
        if (data_ != nullptr) (void)hipFree(data_);
    }

    DeviceTensor(const DeviceTensor&) = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;

    void* data() { return data_; }
    std::size_t bytes() const { return bytes_; }

    void copy_from_host(const void* hostSrc) {
        if (hipMemcpy(data_, hostSrc, bytes_, hipMemcpyHostToDevice) != hipSuccess)
            throw std::runtime_error("hipMemcpy H2D failed");
    }

    void copy_to_host(void* hostDst) const {
        if (hipMemcpy(hostDst, data_, bytes_, hipMemcpyDeviceToHost) != hipSuccess)
            throw std::runtime_error("hipMemcpy D2H failed");
    }

   private:
    void* data_ = nullptr;
    std::size_t bytes_ = 0;
};

#endif  // ROCAL_CPP_TEST_HIP_AVAILABLE

}  // namespace rocaltest

#endif  // ROCAL_TEST_BACKEND_MEMORY_H
