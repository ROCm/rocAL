/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// The data-flow machinery from the plan's worked example (Sec 3.2): DecodeFixture (pipeline #1,
// the shared decoded input), RunOp (pipeline #2, rocAL's actual output through the op under
// test), and CallRpp (the in-process RPP oracle called directly on DecodeFixture's host buffer).
//
// Scope note (also recorded in config_param.hpp and skip_list-seed's commit): this slice is
// image-only and NHWC-only throughout. RpptDesc is built with its dense-stride constructor
// directly; the ND/voxel/padded-width machinery in RPP's own test suite is not ported, since
// rocAL's own batch output tensors are dense and every fixture image in this slice is generated
// pre-sized to the requested decode dimensions (see test/fixtures/generate_jpeg_folder.py and the
// ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED note below).

#ifndef ROCAL_TEST_TENSOR_SETUP_H
#define ROCAL_TEST_TENSOR_SETUP_H

#include <rocal_api.h>
#include <rocal_api_augmentation.h>
#include <rocal_api_data_loaders.h>
#include <rocal_api_data_transfer.h>
#include <rocal_api_info.h>
#include <rocal_api_meta_data.h>
#include <rocal_api_tensor.h>
#include <rocal_api_types.h>
#include <rpp/rpp.h>

#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend_memory.hpp"
#include "config_param.hpp"

namespace rocaltest {

// A dense NHWC uint8 batch pulled out of rocAL (DecodeFixture's input, or RunOp's actual output).
struct HostTensor {
    unsigned n = 0, h = 0, w = 0, c = 0;
    std::vector<std::uint8_t> data;

    std::size_t elements() const { return std::size_t(n) * h * w * c; }
};

inline RocalImageColor color_format(Color color) {
    return color == Color::RGB ? ROCAL_COLOR_RGB24 : ROCAL_COLOR_U8;
}

inline unsigned channels_of(Color color) {
    return color == Color::RGB ? 3u : 1u;
}

// RPP's geometric/interpolation kernels (confirmed empirically: rppt_rotate and rppt_warp_affine
// both silently produced an all-zero output on a 1-channel RpptDesc tagged RpptLayout::NHWC, with
// no such issue on 3-channel NHWC or on any-channel elementwise ops like rppt_brightness) require
// the layout TAG itself to match the channel-count convention rocAL's own decode already uses
// (NCHW/PLN for 1 channel, NHWC/PKD for 3) -- not merely a descriptor with the right strides.
// At c=1 the two tags describe byte-identical dense layouts (hStride=w, wStride=1 either way), so
// this is purely about which internal kernel code path gets selected, not an actual memory
// reinterpretation. CallRpp/CallRpp2 pick the tag from channel count for every op in this slice
// rather than hardcoding NHWC, so this fix applies uniformly instead of being special-cased
// per op.
inline RpptLayout rpp_layout_for(unsigned channels) {
    return channels == 1 ? RpptLayout::NCHW : RpptLayout::NHWC;
}

inline RocalProcessMode process_mode(RppBackend backend) {
    // Matched to each TestConfig's own backend for both DecodeFixture and RunOp (design decision
    // (c) in the plan), so a HIP-grid case never has its decode run on a different process mode
    // than the op it is about to exercise.
    return backend == RPP_HIP_BACKEND ? ROCAL_PROCESS_GPU : ROCAL_PROCESS_CPU;
}

inline const char* fixture_dir(Color color) {
    return color == Color::RGB ? ROCAL_CPP_TEST_FIXTURE_RGB_DIR : ROCAL_CPP_TEST_FIXTURE_GRAY_DIR;
}

// RAII around RocalContext; rocalRelease on destruction regardless of how the pipeline exits.
class RocalPipeline {
   public:
    RocalPipeline(const TestConfig& cfg) {
        ctx_ = rocalCreate(cfg.size.n, process_mode(cfg.backend), /*gpu_id=*/0,
                           /*cpu_thread_count=*/1, /*prefetch_queue_depth=*/2, ROCAL_UINT8);
        if (ctx_ == nullptr) throw std::runtime_error("rocalCreate failed");
    }

    ~RocalPipeline() {
        if (ctx_ != nullptr) rocalRelease(ctx_);
    }

    RocalPipeline(const RocalPipeline&) = delete;
    RocalPipeline& operator=(const RocalPipeline&) = delete;

    RocalContext ctx() const { return ctx_; }

    // Call after every graph-building rocal*() call that can fail silently (returning nullptr),
    // and once more after rocalVerify/rocalRun.
    void check(const char* step) const {
        if (rocalGetStatus(ctx_) != ROCAL_OK) {
            std::ostringstream oss;
            oss << step << ": " << rocalGetErrorMessage(ctx_);
            throw std::runtime_error(oss.str());
        }
    }

   private:
    RocalContext ctx_ = nullptr;
};

// Builds the common reader stage every op test's two pipelines (DecodeFixture and RunOp) start
// from -- same reader, same decode call, same color format and size -- so decode is the one thing
// held identical between "the common input" and "the pipeline that also runs the op under test".
// case 0's reader (unit_tests.cpp lines 570-578, "default: IMAGE READER") is the one ported here;
// the other 28 reader_type branches are out of this slice's scope.
inline RocalTensor add_reader(const RocalPipeline& p, const TestConfig& cfg) {
    const char* path = fixture_dir(cfg.color);
    rocalCreateLabelReader(p.ctx(), path);
    p.check("rocalCreateLabelReader");
    RocalTensor decoded = rocalJpegFileSource(
        p.ctx(), path, color_format(cfg.color), /*internal_shard_count=*/1, /*is_output=*/false,
        /*shuffle=*/false, /*loop=*/false, ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED, cfg.size.w,
        cfg.size.h);
    p.check("rocalJpegFileSource");
    return decoded;
}

// Pulls rocAL's first (and in this slice, only) graph output into a dense host buffer, using the
// shape the tensor itself reports (dims()/layout()) rather than assuming it matches the request --
// a real marshalling bug could legitimately produce a tensor of the wrong shape, and HostTensor
// should carry that mismatch into the comparison rather than silently reinterpreting it.
inline HostTensor read_output(const RocalPipeline& p) {
    RocalTensorList outputs = rocalGetOutputTensors(p.ctx());
    if (outputs == nullptr || outputs->size() == 0)
        throw std::runtime_error("rocalGetOutputTensors returned no outputs");
    rocalTensor* tensor = outputs->at(0);

    if (tensor->data_type() != RocalTensorOutputType::ROCAL_UINT8)
        throw std::runtime_error("read_output: expected a ROCAL_UINT8 output tensor");

    const std::vector<std::size_t> dims = tensor->dims();
    if (dims.size() != 4) throw std::runtime_error("read_output: expected a 4D tensor");

    HostTensor out;
    // Grayscale decode (ROCAL_COLOR_U8) is natively NCHW, not NHWC -- see
    // rocal_api_data_loaders.cpp's reader_output_info() -- and rocalCopy (DecodeFixture's node)
    // takes no output_layout override to fix that up, unlike every augmentation node in this
    // slice's RunOp passes (which all explicitly request ROCAL_NHWC). At c=1 NCHW and NHWC are
    // the same dense byte layout (the channel stride is 1 either way), so both are accepted here
    // and reordered into the same [n,h,w,c] convention HostTensor and the rest of this framework
    // assume throughout.
    if (tensor->layout() == RocalTensorLayout::ROCAL_NHWC) {
        out.n = static_cast<unsigned>(dims[0]);
        out.h = static_cast<unsigned>(dims[1]);
        out.w = static_cast<unsigned>(dims[2]);
        out.c = static_cast<unsigned>(dims[3]);
    } else if (tensor->layout() == RocalTensorLayout::ROCAL_NCHW && dims[1] == 1) {
        out.n = static_cast<unsigned>(dims[0]);
        out.c = static_cast<unsigned>(dims[1]);
        out.h = static_cast<unsigned>(dims[2]);
        out.w = static_cast<unsigned>(dims[3]);
    } else {
        throw std::runtime_error("read_output: expected an NHWC tensor, or an NCHW tensor with c=1");
    }
    out.data.resize(out.elements());
    if (out.data.size() != tensor->data_size())
        throw std::runtime_error("read_output: dims()-derived size does not match data_size()");
    tensor->copy_data(out.data.data(), ROCAL_MEMCPY_HOST);
    return out;
}

// Pipeline #1 (plan Sec 3.2 step 1): reader -> decode -> rocalCopy(is_output=true). The common
// input every op test's RunOp pass and CallRpp oracle both start from.
inline HostTensor DecodeFixture(const TestConfig& cfg) {
    RocalPipeline p(cfg);
    RocalTensor decoded = add_reader(p, cfg);
    rocalCopy(p.ctx(), decoded, /*is_output=*/true);
    p.check("rocalCopy");

    if (rocalVerify(p.ctx()) != ROCAL_OK) p.check("rocalVerify");
    if (rocalRun(p.ctx()) != 0) p.check("rocalRun");

    return read_output(p);
}

// Pipeline #2 (plan Sec 3.2 step 2): reader -> decode -> op under test. `build` receives the
// pipeline and the decoded tensor and must call the one rocal*() augmentation under test, marking
// its result is_output=true, output_datatype=ROCAL_UINT8, and output_layout=ROCAL_NONE (every op
// test in op-tests follows this same contract -- see e.g. tests/brightness_fixed_test.cpp).
// output_layout=ROCAL_NONE ("keep whatever the input already had"), not ROCAL_NHWC, despite this
// slice otherwise being NHWC throughout (see read_output's note on grayscale's native NCHW) --
// empirically, forcing ROCAL_NHWC on a geometric op's single-channel (grayscale) input produces a
// corrupted (not merely mismatched) actual output on the rocAL side, whereas ROCAL_NONE leaves
// grayscale in its native NCHW (byte-identical to NHWC at c=1 anyway) and RGB in its native NHWC,
// so both colors end up correct without the harness ever needing to request an explicit
// conversion.
template <typename BuildFn>
inline HostTensor RunOp(const TestConfig& cfg, BuildFn&& build) {
    RocalPipeline p(cfg);
    RocalTensor decoded = add_reader(p, cfg);
    build(p.ctx(), decoded);
    p.check("augmentation graph build");

    if (rocalVerify(p.ctx()) != ROCAL_OK) p.check("rocalVerify");
    if (rocalRun(p.ctx()) != 0) p.check("rocalRun");

    return read_output(p);
}

// Pipeline #3 (plan Sec 3.2 step 3): the oracle. Calls RPP's own rppt_* function directly, on the
// same backend as `cfg`, against `decoded`'s pixels -- bypassing rocAL's graph layer entirely.
// `invoke` receives everything the kernel itself needs (handle, descriptors, src/dst pointers,
// full-frame ROI, roiType, backend) and must call exactly one rppt_* function with those plus its
// own op-specific parameters (already allocated by the caller -- see tensor_setup.hpp's note on
// PinnedArray below, and e.g. tests/rotate_test.cpp for a worked call).
//
// Every per-image metadata/parameter tensor an op needs (angles, alpha/beta, affine coefficients,
// ROI, mirror flags, ...) should be allocated with PinnedArray, not plain host memory: RPP's own
// docs describe these as accepted from "pinned / HIP memory (for HIP backend) or HOST memory (for
// HOST backend)", and PinnedArray degrades to plain malloc'd memory on a HOST-only build. Only the
// large src/dst image buffers need true device memory on HIP, which is what the DeviceTensor
// branch below provides; CallRpp allocates and manages those two itself so every op test's
// `invoke` lambda can stay backend-agnostic.
// roiX/roiY/roiW/roiH (roiW/roiH default to -1, meaning "same as decoded.w/decoded.h") describe
// the SOURCE region rppt_* should read -- full-frame for most ops, but e.g.
// rppt_crop_mirror_normalize treats this ROI as the crop window itself (see
// tests/crop_mirror_normalize_test.cpp), not a trivial full-frame passthrough.
template <typename InvokeFn>
inline std::vector<std::uint8_t> CallRpp(const TestConfig& cfg, const HostTensor& decoded,
                                         unsigned dstH, unsigned dstW, InvokeFn&& invoke,
                                         int roiX = 0, int roiY = 0, int roiW = -1,
                                         int roiH = -1) {
    const unsigned channels = decoded.c;
    const RpptLayout layout = rpp_layout_for(channels);
    RpptDesc srcDesc(decoded.n, channels, decoded.h, decoded.w, RpptDataType::U8, layout);
    RpptDesc dstDesc(decoded.n, channels, dstH, dstW, RpptDataType::U8, layout);

    PinnedArray roiStorage(decoded.n * sizeof(RpptROI));
    auto* roi = reinterpret_cast<RpptROI*>(roiStorage.data());
    for (unsigned i = 0; i < decoded.n; ++i) {
        roi[i].xywhROI.xy.x = roiX;
        roi[i].xywhROI.xy.y = roiY;
        roi[i].xywhROI.roiWidth = roiW < 0 ? static_cast<int>(decoded.w) : roiW;
        roi[i].xywhROI.roiHeight = roiH < 0 ? static_cast<int>(decoded.h) : roiH;
    }

    RppHandle handle(cfg.backend, decoded.n);

    const std::size_t srcBytes = decoded.elements();
    const std::size_t dstBytes = std::size_t(decoded.n) * dstH * dstW * channels;
    std::vector<std::uint8_t> dstHost(dstBytes);

#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
    if (cfg.backend == RPP_HIP_BACKEND) {
        DeviceTensor srcDev(srcBytes), dstDev(dstBytes);
        srcDev.copy_from_host(decoded.data.data());
        const RppStatus status = invoke(handle, &srcDesc, srcDev.data(), &dstDesc, dstDev.data(),
                                        roi, XYWH, RPP_HIP_BACKEND);
        handle.synchronize();
        if (status != RPP_SUCCESS)
            throw std::runtime_error("CallRpp: rppt_* failed on RPP_HIP_BACKEND");
        dstDev.copy_to_host(dstHost.data());
        return dstHost;
    }
#endif
    // decoded.data is only read by HOST-backend kernels, but rppt_*'s srcPtr parameter is not
    // const-qualified.
    auto* srcPtr = const_cast<std::uint8_t*>(decoded.data.data());
    const RppStatus status =
        invoke(handle, &srcDesc, srcPtr, &dstDesc, dstHost.data(), roi, XYWH, RPP_HOST_BACKEND);
    if (status != RPP_SUCCESS) throw std::runtime_error("CallRpp: rppt_* failed on RPP_HOST_BACKEND");
    return dstHost;
}

// Two-source variant for ops like rppt_blend that read from two separate full-frame source
// buffers of identical shape. Otherwise identical to CallRpp above (full-frame ROI only; no
// op in this slice needs both a cropped ROI and two sources at once).
template <typename InvokeFn>
inline std::vector<std::uint8_t> CallRpp2(const TestConfig& cfg, const HostTensor& src1,
                                          const HostTensor& src2, unsigned dstH, unsigned dstW,
                                          InvokeFn&& invoke) {
    if (src1.n != src2.n || src1.h != src2.h || src1.w != src2.w || src1.c != src2.c)
        throw std::runtime_error("CallRpp2: src1/src2 shape mismatch");

    const unsigned channels = src1.c;
    const RpptLayout layout = rpp_layout_for(channels);
    RpptDesc srcDesc(src1.n, channels, src1.h, src1.w, RpptDataType::U8, layout);
    RpptDesc dstDesc(src1.n, channels, dstH, dstW, RpptDataType::U8, layout);

    PinnedArray roiStorage(src1.n * sizeof(RpptROI));
    auto* roi = reinterpret_cast<RpptROI*>(roiStorage.data());
    for (unsigned i = 0; i < src1.n; ++i) {
        roi[i].xywhROI.xy.x = 0;
        roi[i].xywhROI.xy.y = 0;
        roi[i].xywhROI.roiWidth = static_cast<int>(src1.w);
        roi[i].xywhROI.roiHeight = static_cast<int>(src1.h);
    }

    RppHandle handle(cfg.backend, src1.n);

    const std::size_t srcBytes = src1.elements();
    const std::size_t dstBytes = std::size_t(src1.n) * dstH * dstW * channels;
    std::vector<std::uint8_t> dstHost(dstBytes);

#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
    if (cfg.backend == RPP_HIP_BACKEND) {
        DeviceTensor src1Dev(srcBytes), src2Dev(srcBytes), dstDev(dstBytes);
        src1Dev.copy_from_host(src1.data.data());
        src2Dev.copy_from_host(src2.data.data());
        const RppStatus status = invoke(handle, &srcDesc, src1Dev.data(), src2Dev.data(), &dstDesc,
                                        dstDev.data(), roi, XYWH, RPP_HIP_BACKEND);
        handle.synchronize();
        if (status != RPP_SUCCESS)
            throw std::runtime_error("CallRpp2: rppt_* failed on RPP_HIP_BACKEND");
        dstDev.copy_to_host(dstHost.data());
        return dstHost;
    }
#endif
    auto* src1Ptr = const_cast<std::uint8_t*>(src1.data.data());
    auto* src2Ptr = const_cast<std::uint8_t*>(src2.data.data());
    const RppStatus status = invoke(handle, &srcDesc, src1Ptr, src2Ptr, &dstDesc, dstHost.data(),
                                    roi, XYWH, RPP_HOST_BACKEND);
    if (status != RPP_SUCCESS) throw std::runtime_error("CallRpp2: rppt_* failed on RPP_HOST_BACKEND");
    return dstHost;
}

}  // namespace rocaltest

#endif  // ROCAL_TEST_TENSOR_SETUP_H
