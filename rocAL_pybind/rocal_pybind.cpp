/*
Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc. All rights reserved.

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

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/pytypes.h>
#include <pybind11/numpy.h>
#include <iostream>
#include <pybind11/embed.h>
#include <pybind11/eval.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#if ENABLE_DLPACK
    #include <dlpack/dlpack.h>
#endif
#include "rocal_api_types.h"
#include "rocal_api.h"
#include "rocal_api_tensor.h"
#include "rocal_api_parameters.h"
#include "rocal_api_data_loaders.h"
#include "rocal_api_augmentation.h"
#include "rocal_api_data_transfer.h"
#include "rocal_api_info.h"
namespace py = pybind11;

using float16 = half_float::half;
#define TENSOR_MAX_RANK 4
static_assert(sizeof(float16) == 2, "Bad size");
namespace pybind11 {
namespace detail {
constexpr int NPY_FLOAT16 = 23;

template <>
struct npy_format_descriptor<float16> {
    static constexpr auto name = _("float16");
    static pybind11::dtype dtype() {
        handle ptr = npy_api::get().PyArray_DescrFromType_(NPY_FLOAT16);
        return reinterpret_borrow<pybind11::dtype>(ptr);
    }
};
}  // namespace detail
}  // namespace pybind11
namespace rocal {
using namespace pybind11::literals;  // NOLINT
// PYBIND11_MODULE(rocal_backend_impl, m) {
static void *ctypes_void_ptr(const py::object &object) {
    auto ptr_as_int = getattr(object, "value", py::none());
    if (ptr_as_int.is_none()) {
        return nullptr;
    }
    void *ptr = PyLong_AsVoidPtr(ptr_as_int.ptr());
    return ptr;
}

py::object wrapper_image_name_length(RocalContext context, py::array_t<int> array) {
    auto buf = array.request();
    int *ptr = static_cast<int *>(buf.ptr);
    // call pure C++ function
    int length = rocalGetImageNameLen(context, ptr);
    return py::cast(length);
}

py::object wrapper_image_name(RocalContext context, int array_len) {
    py::array_t<char> array;
    auto buf = array.request();
    char *ptr = static_cast<char *>(buf.ptr);
    ptr = static_cast<char *>(calloc(array_len, sizeof(char)));
    // call pure C++ function
    rocalGetImageName(context, ptr);
    std::string s(ptr);
    free(ptr);
    return py::bytes(s);
}

py::object wrapper_copy_to_tensor(RocalContext context, py::object p,
                                  RocalTensorLayout tensor_format, RocalTensorOutputType tensor_output_type, float multiplier0,
                                  float multiplier1, float multiplier2, float offset0, float offset1, float offset2,
                                  bool reverse_channels, RocalOutputMemType output_mem_type, uint max_roi_height, uint max_roi_width) {
    auto ptr = ctypes_void_ptr(p);
    // call pure C++ function without holding the GIL (may block/wait for processing)
    {
        py::gil_scoped_release release;
        int status = rocalToTensor(context, ptr, tensor_format, tensor_output_type, multiplier0,
                                   multiplier1, multiplier2, offset0, offset1, offset2,
                                   reverse_channels, output_mem_type, max_roi_height, max_roi_width);
    }
    return py::none();
}

py::object wrapperRocalExternalSourceFeedInput(
    RocalContext context, std::vector<std::string> input_images_names,
    py::array &labels, py::list arrays,
    std::vector<ROIxywh> roi_xywh,
    unsigned int max_width, unsigned int max_height, unsigned int channels,
    RocalExternalSourceMode mode, RocalTensorLayout layout, bool eos) {
    std::vector<unsigned char *> uchar_arrays;
    if (input_images_names.size() == 0) {  // Used for mode 1 and mode 2 for passing decoded buffers
        size_t numArrays = py::len(arrays);
        for (size_t i = 0; i < numArrays; i++) {
            py::array_t<unsigned char> arr(arrays[i]);
            py::buffer_info buf = arr.request();
            uchar_arrays.push_back(static_cast<unsigned char *>(buf.ptr));
        }
    }
    bool enable_labels = true;
    if (labels.is_none()) {
        enable_labels = false;
    }
    int status = rocalExternalSourceFeedInput(context, input_images_names, enable_labels, uchar_arrays, roi_xywh, max_width, max_height, channels, mode, layout, eos);

    // Update labels in the tensorList
    if (enable_labels) {
        auto labels_tensor_list = rocalGetImageLabels(context);
        int *labels_ptr = static_cast<int *>(labels.request().ptr);
        for (size_t i = 0; i < labels.size(); i++) {
            labels_tensor_list->at(i)->set_mem_handle(labels_ptr);
            labels_ptr++;
        }
    }
    return py::cast<py::none>(Py_None);
}

    py::object wrapper_one_hot_label_copy(RocalContext context, size_t array_ptr, unsigned num_of_classes, RocalOutputMemType dest_mem_type) {
        void* ptr = reinterpret_cast<void*>(array_ptr);
        // call pure C++ function
        rocalGetOneHotImageLabels(context, ptr, num_of_classes, dest_mem_type);
        return py::cast<py::none>(Py_None);
    }

std::unordered_map<int, std::string> rocalToPybindLayout = {
    {0, "NHWC"},
    {1, "NCHW"},
    {2, "NFHWC"},
    {3, "NFCHW"},
    {4, "NHW"},
    {5, "NFT"},
    {6, "NTF"},
    {7, "NDHWC"},
    {8, "NCDHW"}
};

std::unordered_map<int, std::string> rocalToPybindOutputDtype = {
    {0, "float32"},
    {1, "float16"},
    {2, "uint8"},
    {3, "int8"},
    {4, "uint32"},
    {5, "int32"},
    {6, "int16"},
};

#if ENABLE_DLPACK
    //dlpack functions
    static bool supported_dl_device_type(const DLDeviceType &devType) {
        switch (devType) {
            case kDLROCM:
            case kDLROCMHost:
            case kDLCPU:
                return true;
            default:
                return false;
        }
    }

    static RocalTensorOutputType get_data_type(const DLDataType &dtype) {
        if (dtype.lanes != 1) {
            throw std::runtime_error("Data type lanes != 1 is not supported.");
        }

        switch (dtype.bits) {
            case 8:
                if (dtype.code ==  kDLInt) {
                    return RocalTensorOutputType::ROCAL_INT8;
                } else if (dtype.code == kDLUInt) {
                    return RocalTensorOutputType::ROCAL_UINT8;
                } else {
                    throw std::runtime_error("Data type code for 8 bit type is not supported.");
                }
                break;
            case 32:
                if (dtype.code == kDLInt) {
                    return RocalTensorOutputType::ROCAL_INT32;
                } else if (dtype.code == kDLUInt) {
                    return RocalTensorOutputType::ROCAL_UINT32;
                } else if (dtype.code == kDLFloat) {
                    return RocalTensorOutputType::ROCAL_FP32;
                } else {
                    throw std::runtime_error("Data type code for 32 bit type is not supported.");
                }
                break;
            case 16:
                if (dtype.code == kDLFloat) {
                    return RocalTensorOutputType::ROCAL_FP16;
                } else if (dtype.code == kDLInt) {
                    return RocalTensorOutputType::ROCAL_INT16;
                } else {
                    throw std::runtime_error("Data type code for 16 bit type is not supported.");
                }
                break;
            default:
                throw std::runtime_error("Data type bits is not supporte by dlpack.");
        }
    }

    static RocalOutputMemType get_data_location(const DLDeviceType &devType) {
        switch (devType) {
            case kDLROCM:
                return RocalOutputMemType::ROCAL_MEMCPY_GPU;
            case kDLROCMHost:
            case kDLCPU:
                return RocalOutputMemType::ROCAL_MEMCPY_HOST;
            default:
                throw std::runtime_error("Tensor device type is not supported.");
        }
    }

    static DLDevice generate_dl_device(rocalTensor *rocal_tensor, int device_id) {
        DLDevice dev;

        dev.device_id = device_id;
        switch (rocal_tensor->mem_type()) {
            case RocalOutputMemType::ROCAL_MEMCPY_GPU:
                dev.device_type = kDLROCM;
                break;
            case RocalOutputMemType::ROCAL_MEMCPY_HOST:
                dev.device_type = kDLCPU;
                break;
            default:
                throw std::runtime_error("Device type not supported - cannot generate dl device");
        }
        return dev;
    }

    static DLDataType get_dl_data_type(const RocalTensorOutputType &dtype) {
        DLDataType out;
        out.lanes = 1;

        switch (dtype) {
            case RocalTensorOutputType::ROCAL_UINT8:
                out.bits = 8;
                out.code = kDLUInt;
                break;
            case RocalTensorOutputType::ROCAL_INT8:
                out.bits = 8;
                out.code = kDLInt;
                break;
            case RocalTensorOutputType::ROCAL_UINT32:
                out.bits = 32;
                out.code = kDLUInt;
                break;
            case RocalTensorOutputType::ROCAL_INT32:
                out.bits = 32;
                out.code = kDLInt;
                break;
            case RocalTensorOutputType::ROCAL_FP32:
                out.bits = 32;
                out.code = kDLFloat;
                break;
            case RocalTensorOutputType::ROCAL_INT16:
                out.bits = 16;
                out.code = kDLInt;
                break;
            case RocalTensorOutputType::ROCAL_FP16:
                out.bits = 16;
                out.code = kDLFloat;
                break;
            default:
                throw std::runtime_error("Data type not supported - cannot generate dl data type");
        }

        return out;
    }
#endif

// The reason recorded for the context's last failure, empty if it has none.
static std::string rocal_last_error(RocalContext context) {
    if (context == nullptr)
        return {};
    const char *error = rocalGetErrorMessage(context);
    return error == nullptr ? std::string() : std::string(error);
}

// Builds the message for an entry point that failed. An entry point that threw internally
// recorded its reason through ROCAL_PRINT_EXCEPTION, but the argument checks in
// ROCAL_INVALID_CONTEXT_ERR and ROCAL_INVALID_INPUT_ERR only log theirs. The context holds the
// last reason until it is destroyed, so `last_error` - read just before the call - is what
// tells the two apart: an unchanged message means this call most likely recorded nothing and
// the one in the context belongs to an earlier call.
//
// Most likely, not certainly: the context keeps only the last message, so two calls that fail
// for the same reason read back identical text and the second looks like it recorded nothing.
// Telling the two apart exactly would need a counter on the context reachable from here, and
// the bindings only see the public API. Report the message either way rather than drop it, and
// attribute it to the context instead of to this call, so the reason survives the ambiguous
// case without the wording claiming more than is known.
static std::string rocal_failure_message(const char *op_name, RocalContext context, const std::string &last_error) {
    std::string message = std::string("rocAL operator '") + op_name + "' failed: ";
    if (context == nullptr)
        return message + "invalid rocAL context";
    std::string error = rocal_last_error(context);
    if (error.empty())
        return message + "the operator rejected its arguments, see the rocAL error output above";
    if (error == last_error)
        return message + "the operator rejected its arguments; the last error recorded on this context was: " + error;
    return message + error;
}

// Wraps an entry point that adds an operator to the graph so that a failure raises in Python at
// the call that caused it. Without this the caller gets an ordinary tensor or None back and only
// finds out at set_outputs() - or, when the result is never used as a pipeline output, not at
// all, and goes on to run a graph the operator never joined. See ROCm/rocAL#537.
template <typename R, typename... Args>
static auto check_op(const char *op_name, R (*api_fn)(RocalContext, Args...)) {
    static_assert(std::is_pointer_v<R>, "check_op() expects an entry point that returns a tensor");
    return [op_name, api_fn](RocalContext context, Args... args) -> R {
        std::string last_error = rocal_last_error(context);
        R output = api_fn(context, std::forward<Args>(args)...);
        if (output == nullptr)
            throw std::runtime_error(rocal_failure_message(op_name, context, last_error));
        return output;
    };
}

// Binds a graph-building entry point under `name`, reporting its failures as Python exceptions.
// Use this instead of module.def() for every reader, decoder and augmentation.
#define ROCAL_DEF_OP(module, name, api_fn, ...) module.def(name, check_op(name, &api_fn), __VA_ARGS__)

PYBIND11_MODULE(rocal_pybind, m) {
    m.doc() = "Python bindings for the C++ portions of ROCAL";

    // Add version attribute
#ifdef ROCAL_VERSION
    m.attr("__version__") = ROCAL_VERSION;
#else
    m.attr("__version__") = "unknown";
#endif

    // Reports whether librocal was built with the PythonFunction operator. Disabled by default,
    // see https://github.com/ROCm/rocAL/issues/522.
#ifdef ROCAL_PYTHON_FUNCTION
    m.attr("ROCAL_PYTHON_FUNCTION_ENABLED") = true;
#else
    m.attr("ROCAL_PYTHON_FUNCTION_ENABLED") = false;
#endif

    // Bind the C++ structure
    // rocal_api.h
    m.def("rocalCreate", &rocalCreate, "Creates context with the arguments sent and returns it", py::return_value_policy::reference);
    m.def("rocalVerify", [](RocalContext ctx) {
        py::gil_scoped_release release;
        return rocalVerify(ctx);
    });
    m.def("rocalRun", [](RocalContext ctx) {
        RocalStatus status;
        {
            py::gil_scoped_release release;
            status = rocalRun(ctx);
        }
        // The iterators treat any non-OK status as the end of the epoch. Raise instead when the
        // pipeline actually failed, so the error is not mistaken for a finished epoch and silently
        // turned into StopIteration. Only a failure captures a message.
        if (status != ROCAL_OK) {
            const char* err = rocalGetErrorMessage(ctx);
            if (err && *err)
                throw std::runtime_error(err);
        }
        return status;
    }, py::return_value_policy::reference);
    m.def("rocalRelease", &rocalRelease, py::return_value_policy::reference, py::call_guard<py::gil_scoped_release>());
    m.def("rocalSerialize", [](RocalContext context) {
        size_t size;
        RocalStatus status = rocalSerialize(context, &size);
        if (status != ROCAL_OK) {
            throw std::runtime_error("Failed to serialize pipeline");
        }
        // Allocate size+1 bytes to handle null terminator safely
        std::vector<char> buffer(size + 1, '\0');
        status = rocalGetSerializedString(context, buffer.data());
        if (status != ROCAL_OK) {
            throw std::runtime_error("Failed to get serialized string");
        }

        // Return only the first 'size' bytes as Python bytes object
        return py::bytes(buffer.data(), size);
    }, "Returns the serialized pipeline as string");
    m.def("rocalDeserialize", &rocalDeserialize, "Creates context from the serialized string", py::return_value_policy::reference);
    // Return the serialized checkpoint blob as Python bytes.
    m.def("checkpoint", [](RocalContext context) {
        size_t size = 0;  // Serialized checkpoint size in bytes.
        RocalStatus status = rocalCheckpoint(context, &size);
        if (status != ROCAL_OK) {
            throw std::runtime_error("Failed to serialize checkpoint");
        }
        if (size == 0) {
            throw std::runtime_error("Serialized checkpoint is empty");
        }
        std::string serialized_ckpt(size, '\0');  // Buffer for checkpoint bytes.
        status = rocalGetSerializedCheckpointString(context, serialized_ckpt.data());
        if (status != ROCAL_OK) {
            throw std::runtime_error("Failed to get serialized checkpoint string");
        }
        return py::bytes(serialized_ckpt);
    }, "Returns the serialized checkpoint as Python bytes");
    // Restore pipeline state from a checkpoint bytes object.
    m.def("restoreFromCheckpoint", [](RocalContext context, py::bytes checkpoint_bytes) {
        std::string ckpt = checkpoint_bytes;  // Checkpoint blob copied from Python.
        RocalStatus status = rocalRestoreFromSerializedCheckpoint(context, ckpt.data(), ckpt.size());
        if (status != ROCAL_OK) {
            throw std::runtime_error("Failed to restore from checkpoint");
        }
    }, "Restores the pipeline from a checkpoint bytes object");
    // rocal_api_types.h
    py::class_<TimingInfo>(m, "TimingInfo")
        .def_readwrite("load_time", &TimingInfo::load_time)
        .def_readwrite("decode_time", &TimingInfo::decode_time)
        .def_readwrite("process_time", &TimingInfo::process_time)
        .def_readwrite("transfer_time", &TimingInfo::transfer_time);
    py::class_<rocalTensor>(m, "rocalTensor")
#if ENABLE_DLPACK
            .def(
                "__dlpack__",
                [](rocalTensor *rocal_tensor, int device_id) {
                    DLManagedTensor *dmtensor = new DLManagedTensor;
                    dmtensor->deleter = [](DLManagedTensor *self) {
                        delete[] self->dl_tensor.shape;
                        delete[] self->dl_tensor.strides;
                        delete self;
                    };

                    try {
                        DLTensor &dtensor = dmtensor->dl_tensor;

                        dtensor.device = generate_dl_device(rocal_tensor, device_id);

                        // Set up ndim
                        dtensor.ndim = rocal_tensor->num_of_dims();

                        // Set up data
                        dtensor.data = rocal_tensor->buffer();
                        dtensor.byte_offset = 0;

                        // Set up shape
                        dtensor.shape = new int64_t[dtensor.ndim];
                        std::vector<size_t> rocal_shape = rocal_tensor->dims();
                        for (int32_t i = 0; i < dtensor.ndim; ++i) {
                            dtensor.shape[i] = static_cast<int64_t>(rocal_shape[i]);
                        }

                        // Set up dtype
                        dtensor.dtype = get_dl_data_type(rocal_tensor->data_type());

                        // Set up strides
                        dtensor.strides = new int64_t[dtensor.ndim];
                        std::vector<size_t> rocal_strides = rocal_tensor->strides();
                        for (int32_t i = 0; i < dtensor.ndim; i++) {
                            dtensor.strides[i] = static_cast<int64_t>(rocal_strides[i]) / rocal_tensor->data_type_size();
                        }
                    } catch (...) {
                        delete[] dmtensor->dl_tensor.shape;
                        delete[] dmtensor->dl_tensor.strides;
                        delete dmtensor;
                    }

                    py::capsule cap(dmtensor, "dltensor", [](PyObject *ptr) {
                        if (PyCapsule_IsValid(ptr, "dltensor")) {
                            // If consumer didn't delete the tensor,
                            if (auto *dlTensor = static_cast<DLManagedTensor *>(
                                    PyCapsule_GetPointer(ptr, "dltensor"))) {
                                // Delete the tensor.
                                if (dlTensor->deleter != nullptr) {
                                    dlTensor->deleter(dlTensor);
                                }
                            }
                        }
                    });
                    return cap;
                }, 
                R"code(
                    Returns a dlpack tensor for rocalTensor
                    )code"
            )
            .def("dlpack_device",
                [] (rocalTensor *rocal_tensor, int device_id) {
                    DLDevice dev = generate_dl_device(rocal_tensor, device_id);
                    return py::make_tuple(py::int_(static_cast<int>(dev.device_type)),
                                        py::int_(static_cast<int>(dev.device_id)));
                },
                R"code(
                    Returns the dlpack device based on rocal tensor requested by user
                    )code"
            )
            .def("from_dlpack",
                [] (py::object src, RocalTensorLayout elayout, rocalTensor *output_tensor) {
                    if (hasattr(src, "__dlpack__")) {
                        // Quickly check if we support the device
                        if (hasattr(src, "__dlpack_device__")) {
                            py::tuple dlpackDevice =
                                src.attr("__dlpack_device__")().cast<py::tuple>();
                            auto devType =
                                static_cast<DLDeviceType>(dlpackDevice[0].cast<int>());
                            if (!supported_dl_device_type(devType)) {
                                throw std::runtime_error(
                                    "Tensor device type is not supported.");
                            }
                        }

                        py::capsule cap = src.attr("__dlpack__")().cast<py::capsule>();

                        if (DLManagedTensor *tensor =
                                static_cast<DLManagedTensor *>(cap.get_pointer())) {
                            // set up
                            cap.set_name("used_dltensor");
                            DLTensor dtensor = tensor->dl_tensor;

                            //
                            // do work
                            //

                            // device
                            if (!supported_dl_device_type(dtensor.device.device_type)) {
                                throw std::runtime_error(
                                    "Tensor device type is not supported.");
                            }
                            RocalOutputMemType dloc = get_data_location(dtensor.device.device_type);

                            // dtype
                            RocalTensorOutputType dtype(get_data_type(dtensor.dtype));

                            // layout
                            RocalTensorLayout layout(elayout);
                            output_tensor->set_tensor_layout(layout);

                            // ndim
                            unsigned ndim = output_tensor->num_of_dims();
                            ndim = dtensor.ndim == 0 ? 1 : static_cast<unsigned>(dtensor.ndim);
                            if (ndim < 1 || ndim > TENSOR_MAX_RANK) {
                                throw std::runtime_error("Tensor ndim is invalid.");
                            }

                            // shape 
                            if (!dtensor.shape) {
                                throw std::runtime_error("Tensor shape is null.");
                            }
                            std::vector<size_t> dims;
                            for (int i = 0; i < output_tensor->num_of_dims(); i++) {
                                dims[i] = static_cast<size_t>(dtensor.shape[i]);
                            }
                            // calculates strides within this function
                            output_tensor->set_dims(dims);

                            // clean up - dlpack
                            if (tensor->deleter) {
                                tensor->deleter(tensor);
                            }
                        }

                        return output_tensor;
                    }
                    throw std::runtime_error("Object does not contain a __dlpack__ attribute.");
                }

            )
#else
    .def(
                "__dlpack__",
                [](rocalTensor *rocal_tensor, int device_id) {
                    throw std::runtime_error("Dlpack not installed. Please use CPU backend or try again after installing dlpack.");
                }
        )
#endif
        .def(
            "__add__",
            [](rocalTensor *output_tensor, rocalTensor *output_tensor1) {
                py::object fn_module = py::module::import("amd.rocal.fn");
                auto fn_call = fn_module.attr("tensor_add_tensor_float")(output_tensor, output_tensor1).cast<RocalTensor>();
                return fn_call;
            },
            R"code(
                Adds a node for arithmetic operation
                )code",
            py::return_value_policy::reference)
        .def(
            "__mul__",
            [](rocalTensor *output_tensor, float scalar) {
                py::object fn_module = py::module::import("amd.rocal.fn");
                auto fn_call = fn_module.attr("tensor_mul_scalar_float")(output_tensor, "scalar"_a = scalar).cast<RocalTensor>();
                return fn_call;
            },
            R"code(
                Returns a tensor
                Adds a node for arithmetic operation
                )code",
            py::return_value_policy::reference)
        .def(
            "max_shape",
            [](rocalTensor &output_tensor) {
                return output_tensor.shape();
            },
            R"code(
                Returns a tensor buffer's shape.
                )code")
        .def(
            "batch_size",
            [](rocalTensor &output_tensor) {
                return output_tensor.dims().at(0);
            },
            R"code(
                Returns a tensor batch size.
                )code")
        .def(
            "layout", [](rocalTensor &output_tensor) {
                return rocalToPybindLayout[(int)output_tensor.layout()];
            },
            R"code(
                Returns layout of tensor.
                )code")
        .def(
            "dtype", [](rocalTensor &output_tensor) {
                return rocalToPybindOutputDtype[(int)output_tensor.data_type()];
            },
            R"code(
                Returns dtype of tensor.
                )code")
        .def(
            "dimensions", [](rocalTensor &output_tensor) {
                return output_tensor.dims();
            },
            R"code(
                Returns dims of tensor.
                )code")
        .def(
            "roi_dims_size", [](rocalTensor &output_tensor) {
                return output_tensor.get_roi_dims_size();
            },
            R"code(
                Returns the number of dims for ROI data
                )code")
        .def(
            "copy_roi", [](rocalTensor &output_tensor, py::array array) {
                auto buf = array.request();
                output_tensor.copy_roi(static_cast<void *>(buf.ptr));
            },
            R"code(
                Copies the ROI data to numpy arrays.
                )code")
        .def(
            "copy_data", [](rocalTensor &output_tensor, py::object p, RocalOutputMemType external_mem_type) {
                auto ptr = ctypes_void_ptr(p);
                py::gil_scoped_release release;
                output_tensor.copy_data(static_cast<void *>(ptr), external_mem_type);
            },
            py::return_value_policy::reference,
            R"code(
                Copies the ring buffer data to python buffer pointers.
                )code")
        .def(
            "copy_data", [](rocalTensor &output_tensor, py::array array) {
                auto buf = array.request();
                py::gil_scoped_release release;
                output_tensor.copy_data(static_cast<void *>(buf.ptr), RocalOutputMemType::ROCAL_MEMCPY_HOST);
            },
            py::return_value_policy::reference,
            R"code(
                Copies the ring buffer data to numpy arrays.
                )code")
        .def(
            "copy_data", [](rocalTensor &output_tensor, long array) {
                py::gil_scoped_release release;
                output_tensor.copy_data((void *)array, RocalOutputMemType::ROCAL_MEMCPY_GPU);
            },
            py::return_value_policy::reference,
            R"code(
                Copies the ring buffer data to cupy arrays.
                )code")
        .def(
            "copy_data", [](rocalTensor &output_tensor, py::object p, uint x_offset, uint y_offset, uint roi_width, uint roi_height) {
                auto ptr = ctypes_void_ptr(p);
                py::gil_scoped_release release;
                output_tensor.copy_data(static_cast<void *>(ptr), x_offset, y_offset, roi_width, roi_height);
            },
            R"code(
                Copies the ring buffer data to python buffer pointers given a ROI with dimensions in x and y direction.
                )code")
        .def(
            "at", [](rocalTensor &output_tensor, uint idx) {
                std::vector<size_t> stride_per_sample(output_tensor.strides());
                stride_per_sample.erase(stride_per_sample.begin());
                std::vector<size_t> dims(output_tensor.dims());
                dims.erase(dims.begin());
                py::array numpy_array;
                switch (output_tensor.data_type()) {
                    case RocalTensorOutputType::ROCAL_UINT8:
                        numpy_array = py::array(py::buffer_info(
                            (static_cast<unsigned char *>(output_tensor.buffer())) + idx * (output_tensor.strides()[0] / sizeof(unsigned char)),
                            sizeof(unsigned char),
                            py::format_descriptor<unsigned char>::format(),
                            output_tensor.num_of_dims() - 1,
                            dims,
                            stride_per_sample));
                        break;
                    case RocalTensorOutputType::ROCAL_FP32:
                        numpy_array = py::array(py::buffer_info(
                            (static_cast<float *>(output_tensor.buffer())) + idx * (output_tensor.strides()[0] / sizeof(float)),
                            sizeof(float),
                            py::format_descriptor<float>::format(),
                            output_tensor.num_of_dims() - 1,
                            dims,
                            stride_per_sample));
                        break;
                    default:
                        throw py::type_error("Unknown rocAL data type");
                }
                return numpy_array;
            },
            "idx"_a,
            R"code(
                Returns a rocal tensor at given position `idx` in the rocalTensorlist.
                )code",
            py::keep_alive<0, 1>());
    py::class_<rocalTensorList>(m, "rocalTensorList")
        .def(
            "__getitem__",
            [](rocalTensorList &output_tensor_list, uint idx) {
                return output_tensor_list.at(idx);
            },
            R"code(
                Returns a tensor at given position in the list.
                )code")

        .def(
            "at",
            [](rocalTensorList &output_tensor_list, uint idx) {
                auto output_tensor = output_tensor_list.at(idx);
                py::array numpy_array;
                switch (output_tensor->data_type()) {
                    case RocalTensorOutputType::ROCAL_UINT8:
                        numpy_array = py::array(py::buffer_info(
                            static_cast<unsigned char *>(output_tensor->buffer()),
                            sizeof(unsigned char),
                            py::format_descriptor<unsigned char>::format(),
                            output_tensor->num_of_dims(),
                            output_tensor->dims(),
                            output_tensor->strides()));
                        break;
                    case RocalTensorOutputType::ROCAL_FP32:
                        numpy_array = py::array(py::buffer_info(
                            static_cast<float *>(output_tensor->buffer()),
                            sizeof(float),
                            py::format_descriptor<float>::format(),
                            output_tensor->num_of_dims(),
                            output_tensor->dims(),
                            output_tensor->strides()));
                        break;
                    default:
                        throw py::type_error("Unknown rocAL data type");
                }
                return numpy_array;
            },
            "idx"_a,
            R"code(
                Returns a rocal tensor at given position `i` in the rocalTensorlist.
                )code",
            py::keep_alive<0, 1>());
py::class_<rocalListOfTensorList>(m, "rocalListOfTensorList")
        .def(
            "__getitem__",
            [](rocalListOfTensorList &output_tensor_list, uint idx) {
                return output_tensor_list.at(idx);
            },
            R"code(
                Returns a TensorList at given position in the list.
                )code",
            py::return_value_policy::reference);
    py::class_<RocalPipelineParams>(m, "RocalPipelineParams")
        .def(py::init<>())
        .def_readwrite("batch_size", &RocalPipelineParams::batch_size)
        .def_readwrite("num_threads", &RocalPipelineParams::num_threads)
        .def_readwrite("prefetch_queue_depth", &RocalPipelineParams::prefetch_queue_depth)
        .def_readwrite("device_id", &RocalPipelineParams::device_id)
        .def_readwrite("rocal_cpu", &RocalPipelineParams::rocal_cpu)
        .def_readwrite("seed", &RocalPipelineParams::seed);
    py::module types_m = m.def_submodule("types");
    types_m.doc() = "Datatypes and options used by ROCAL";
    py::enum_<RocalStatus>(types_m, "RocalStatus", "Status info")
        .value("OK", ROCAL_OK)
        .value("CONTEXT_INVALID", ROCAL_CONTEXT_INVALID)
        .value("RUNTIME_ERROR", ROCAL_RUNTIME_ERROR)
        .value("UPDATE_PARAMETER_FAILED", ROCAL_UPDATE_PARAMETER_FAILED)
        .value("INVALID_PARAMETER_TYPE", ROCAL_INVALID_PARAMETER_TYPE)
        .export_values();
    py::enum_<RocalProcessMode>(types_m, "RocalProcessMode", "Processing mode")
        .value("GPU", ROCAL_PROCESS_GPU)
        .value("CPU", ROCAL_PROCESS_CPU)
        .export_values();
    py::enum_<RocalTensorOutputType>(types_m, "RocalTensorOutputType", "Tensor types")
        .value("FLOAT", ROCAL_FP32)
        .value("FLOAT16", ROCAL_FP16)
        .value("UINT8", ROCAL_UINT8)
        .value("INT16", ROCAL_INT16)
        .value("INT32", ROCAL_INT32)
        .value("INT8", ROCAL_INT8)
        .value("UINT32", ROCAL_UINT32)
        .export_values();
    py::enum_<RocalOutputMemType>(types_m, "RocalOutputMemType", "Output memory types")
        .value("HOST_MEMORY", ROCAL_MEMCPY_HOST)
        .value("DEVICE_MEMORY", ROCAL_MEMCPY_GPU)
        .value("PINNED_MEMORY", ROCAL_MEMCPY_PINNED)
        .export_values();
    py::enum_<RocalResizeScalingMode>(types_m, "RocalResizeScalingMode", "Decode size policies")
        .value("SCALING_MODE_DEFAULT", ROCAL_SCALING_MODE_DEFAULT)
        .value("SCALING_MODE_STRETCH", ROCAL_SCALING_MODE_STRETCH)
        .value("SCALING_MODE_NOT_SMALLER", ROCAL_SCALING_MODE_NOT_SMALLER)
        .value("SCALING_MODE_NOT_LARGER", ROCAL_SCALING_MODE_NOT_LARGER)
        .value("SCALING_MODE_MIN_MAX", ROCAL_SCALING_MODE_MIN_MAX)
        .export_values();
    py::enum_<RocalResizeInterpolationType>(types_m, "RocalResizeInterpolationType", "Decode size policies")
        .value("NEAREST_NEIGHBOR_INTERPOLATION", ROCAL_NEAREST_NEIGHBOR_INTERPOLATION)
        .value("LINEAR_INTERPOLATION", ROCAL_LINEAR_INTERPOLATION)
        .value("CUBIC_INTERPOLATION", ROCAL_CUBIC_INTERPOLATION)
        .value("LANCZOS_INTERPOLATION", ROCAL_LANCZOS_INTERPOLATION)
        .value("GAUSSIAN_INTERPOLATION", ROCAL_GAUSSIAN_INTERPOLATION)
        .value("TRIANGULAR_INTERPOLATION", ROCAL_TRIANGULAR_INTERPOLATION)
        .export_values();
    py::enum_<RocalImageSizeEvaluationPolicy>(types_m, "RocalImageSizeEvaluationPolicy", "Decode size policies")
        .value("MAX_SIZE", ROCAL_USE_MAX_SIZE)
        .value("USER_GIVEN_SIZE", ROCAL_USE_USER_GIVEN_SIZE)
        .value("MOST_FREQUENT_SIZE", ROCAL_USE_MOST_FREQUENT_SIZE)
        .value("MAX_SIZE_ORIG", ROCAL_USE_MAX_SIZE_RESTRICTED)
        .value("USER_GIVEN_SIZE_ORIG", ROCAL_USE_USER_GIVEN_SIZE_RESTRICTED)
        .export_values();
    py::enum_<RocalImageColor>(types_m, "RocalImageColor", "Image type")
        .value("RGB", ROCAL_COLOR_RGB24)
        .value("BGR", ROCAL_COLOR_BGR24)
        .value("GRAY", ROCAL_COLOR_U8)
        .value("RGB_PLANAR", ROCAL_COLOR_RGB_PLANAR)
        .export_values();
    py::enum_<RocalTensorLayout>(types_m, "RocalTensorLayout", "Tensor layout type")
        .value("NONE", ROCAL_NONE)
        .value("NHWC", ROCAL_NHWC)
        .value("NCHW", ROCAL_NCHW)
        .value("NFHWC", ROCAL_NFHWC)
        .value("NFCHW", ROCAL_NFCHW)
        .value("NHW", ROCAL_NHW)
        .value("NFT", ROCAL_NFT)
        .value("NTF", ROCAL_NTF)
        .value("NDHWC", ROCAL_NDHWC)
        .value("NCDHW", ROCAL_NCDHW)
        .export_values();
    py::enum_<RocalDecodeDevice>(types_m, "RocalDecodeDevice", "Decode device type")
        .value("HARDWARE_DECODE", ROCAL_HW_DECODE)
        .value("SOFTWARE_DECODE", ROCAL_SW_DECODE)
        .export_values();
    py::enum_<RocalDecoderType>(types_m, "RocalDecoderType", "Rocal Decoder Type")
        .value("DECODER_TJPEG", ROCAL_DECODER_TJPEG)
        .value("DECODER_VIDEO_FFMPEG_SW", ROCAL_DECODER_VIDEO_FFMPEG_SW)
        .value("DECODER_AUDIO_GENERIC", ROCAL_DECODER_AUDIO_GENERIC)
        .value("DECODER_VIDEO_ROCDECODE", ROCAL_DECODER_VIDEO_ROCDECODE)
        .value("DECODER_ROCJPEG", ROCAL_DECODER_ROCJPEG)
        .export_values();
    py::enum_<RocalExternalSourceMode>(types_m, "RocalExternalSourceMode", "Rocal Extrernal Source Mode")
        .value("EXTSOURCE_FNAME", ROCAL_EXTSOURCE_FNAME)
        .value("EXTSOURCE_RAW_COMPRESSED", ROCAL_EXTSOURCE_RAW_COMPRESSED)
        .value("EXTSOURCE_RAW_UNCOMPRESSED", ROCAL_EXTSOURCE_RAW_UNCOMPRESSED)
        .export_values();
    py::enum_<RocalAudioBorderType>(types_m,"RocalAudioBorderType", "Rocal Audio Border Type")
        .value("ZERO", ROCAL_ZERO)
        .value("CLAMP", ROCAL_CLAMP)
        .value("REFLECT", ROCAL_REFLECT)
        .export_values();
    py::enum_<RocalOutOfBoundsPolicy>(types_m, "RocalOutOfBoundsPolicy", "Rocal Audio Out Of Bounds Policy")
        .value("PAD", ROCAL_PAD)
        .value("TRIMTOSHAPE", ROCAL_TRIMTOSHAPE)
        .value("ERROR", ROCAL_ERROR)
        .export_values();
    py::enum_<RocalMelScaleFormula>(types_m, "RocalMelScaleFormula", "Rocal Audio Mel Formula")
        .value("MELSCALE_SLANEY", ROCAL_MELSCALE_SLANEY)
        .value("MELSCALE_HTK", ROCAL_MELSCALE_HTK)
        .export_values();
    py::enum_<RocalLastBatchPolicy>(types_m, "RocalLastBatchPolicy", "Rocal Last Batch Policy")
        .value("LAST_BATCH_FILL", ROCAL_LAST_BATCH_FILL)
        .value("LAST_BATCH_DROP", ROCAL_LAST_BATCH_DROP)
        .value("LAST_BATCH_PARTIAL", ROCAL_LAST_BATCH_PARTIAL)
        .export_values();
    py::enum_<RocalMissingComponentsBehaviour>(types_m, "RocalMissingComponentsBehaviour", "Rocal Missing components behavior")
        .value("MISSING_COMPONENT_ERROR", ROCAL_MISSING_COMPONENT_ERROR)
        .value("MISSING_COMPONENT_SKIP", ROCAL_MISSING_COMPONENT_SKIP)
        .value("MISSING_COMPONENT_EMPTY", ROCAL_MISSING_COMPONENT_EMPTY)
        .export_values();
    py::enum_<RocalImageBorderType>(types_m,"RocalImageBorderType", "Rocal Image Border Type")
        .value("REPLICATE", ROCAL_REPLICATE)
        .value("CONSTANT", ROCAL_CONSTANT)
        .value("REFLECT_NO_EDGE", ROCAL_REFLECT_NO_EDGE)
        .export_values();
    // Bitwise Ops enum
    py::enum_<RocalBitwiseOp>(types_m, "RocalBitwiseOp", "Bitwise operation selector")
        .value("BITWISE_AND", ROCAL_BITWISE_AND)
        .value("BITWISE_OR",  ROCAL_BITWISE_OR)
        .value("BITWISE_XOR", ROCAL_BITWISE_XOR)
        .value("BITWISE_NOT", ROCAL_BITWISE_NOT)
        .export_values();
    py::class_<ROIxywh>(m, "ROIxywh")
        .def(py::init<>())
        .def_readwrite("x", &ROIxywh::x)
        .def_readwrite("y", &ROIxywh::y)
        .def_readwrite("w", &ROIxywh::w)
        .def_readwrite("h", &ROIxywh::h);
    py::class_<RocalShardingInfo>(m, "RocalShardingInfo")
        .def(py::init<>())
        .def(py::init<RocalLastBatchPolicy, bool, bool, int>())
        .def_readwrite("last_batch_policy", &RocalShardingInfo::last_batch_policy)
        .def_readwrite("pad_last_batch_repeated", &RocalShardingInfo::pad_last_batch_repeated)
        .def_readwrite("stick_to_shard", &RocalShardingInfo::stick_to_shard)
        .def_readwrite("shard_size", &RocalShardingInfo::shard_size);
    py::class_<RocalNSROutput>(m, "RocalNSROutput")
        .def(py::init<>())
        .def_readonly("anchor", &RocalNSROutput::anchor)
        .def_readonly("shape", &RocalNSROutput::shape);
    py::class_<CameraMatrix>(m, "CameraMatrix")
        .def(py::init<>())
        .def_readwrite("fx", &CameraMatrix::fx)
        .def_readwrite("cx", &CameraMatrix::cx)
        .def_readwrite("fy", &CameraMatrix::fy)
        .def_readwrite("cy", &CameraMatrix::cy);
    py::class_<DistortionCoeffs>(m, "DistortionCoeffs")
        .def(py::init<>())
        .def_readwrite("k1", &DistortionCoeffs::k1)
        .def_readwrite("k2", &DistortionCoeffs::k2)
        .def_readwrite("p1", &DistortionCoeffs::p1)
        .def_readwrite("p2", &DistortionCoeffs::p2)
        .def_readwrite("k3", &DistortionCoeffs::k3);
    // rocal_api_info.h
    m.def("getRemainingImages", &rocalGetRemainingImages);
    m.def("getImageName", &wrapper_image_name);
    m.def("getImageId", [](RocalContext context, py::array_t<int> array) {
        auto buf = array.request();
        int *ptr = static_cast<int *>(buf.ptr);
        return rocalGetImageId(context, ptr);
    });
    m.def("getImageNameLen", &wrapper_image_name_length);
    m.def("getStatus", &rocalGetStatus);
    m.def("setOutputs", &rocalSetOutputs);
    m.def("tfReader", &rocalCreateTFReader, py::return_value_policy::reference);
    m.def("tfReaderDetection", &rocalCreateTFReaderDetection, py::return_value_policy::reference);
#ifdef ROCAL_LMDB
    m.def("caffeReader", &rocalCreateCaffeLMDBLabelReader, py::return_value_policy::reference);
    m.def("caffe2Reader", &rocalCreateCaffe2LMDBLabelReader, py::return_value_policy::reference);
    m.def("caffeReaderDetection", &rocalCreateCaffeLMDBReaderDetection, py::return_value_policy::reference);
    m.def("caffe2ReaderDetection", &rocalCreateCaffe2LMDBReaderDetection, py::return_value_policy::reference);
#endif
    m.def("mxnetReader", &rocalCreateMXNetReader, py::return_value_policy::reference);
    m.def("webDatasetReader", &rocalCreateWebDatasetReader, py::return_value_policy::reference);
    m.def("isEmpty", &rocalIsEmpty);
    m.def("getStatus", rocalGetStatus);
    m.def("rocalGetErrorMessage", &rocalGetErrorMessage);
    m.def("getTimingInfo", &rocalGetTimingInfo);
    m.def("labelReader", &rocalCreateLabelReader, py::return_value_policy::reference);
    m.def("cocoReader", &rocalCreateCOCOReader, py::return_value_policy::reference);
    m.def("getLastBatchPaddedSize", &rocalGetLastBatchPaddedSize, py::return_value_policy::reference);
    // rocal_api_meta_data.h
    m.def("randomBBoxCrop", &rocalRandomBBoxCrop);
    m.def("boxEncoder", &rocalBoxEncoder);
    m.def("boxIouMatcher", &rocalBoxIouMatcher);
    m.def("cifar10LabelReader", &rocalCreateTextCifar10LabelReader, py::return_value_policy::reference);
    m.def("getImgSizes", [](RocalContext context, py::array_t<int> array) {
        auto buf = array.request();
        int *ptr = static_cast<int *>(buf.ptr);
        rocalGetImageSizes(context, ptr);
    });
    m.def("roiRandomCrop", &rocalROIRandomCrop, py::return_value_policy::reference);
    m.def("randomObjectBbox", &rocalRandomObjectBbox, py::return_value_policy::reference);
    m.def("getROIImgSizes", [](RocalContext context, py::array_t<int> array) {
        auto buf = array.request();
        int *ptr = static_cast<int *>(buf.ptr);
        rocalGetROIImageSizes(context, ptr);
    });
    // rocal_api_parameter.h
    m.def("setSeed", &rocalSetSeed);
    m.def("getSeed", &rocalGetSeed);
    m.def("createIntUniformRand", &rocalCreateIntUniformRand, py::return_value_policy::reference);
    m.def("createFloatUniformRand", &rocalCreateFloatUniformRand, py::return_value_policy::reference);
    m.def(
        "createIntRand", [](std::vector<int> values, std::vector<double> frequencies) {
            return rocalCreateIntRand(values.data(), frequencies.data(), values.size());
        },
        py::return_value_policy::reference);
    m.def("createFloatRand", &rocalCreateFloatRand, py::return_value_policy::reference);
    m.def("createIntParameter", &rocalCreateIntParameter, py::return_value_policy::reference);
    m.def("createFloatParameter", &rocalCreateFloatParameter, py::return_value_policy::reference);
    m.def("updateIntRand", &rocalUpdateIntUniformRand);
    m.def("updateFloatRand", &rocalUpdateFloatUniformRand);
    m.def("updateIntParameter", &rocalUpdateIntParameter);
    m.def("updateFloatParameter", &rocalUpdateFloatParameter);
    m.def("getIntValue", &rocalGetIntValue);
    m.def("getFloatValue", &rocalGetFloatValue);
    // rocal_api_data_transfer.h
    m.def("rocalToTensor", &wrapper_copy_to_tensor);
    m.def("getOutputTensors", [](RocalContext context) {
        rocalTensorList *output_tensor_list = nullptr;
        {
            // May block on ring buffer - release GIL while waiting
            py::gil_scoped_release release;
            output_tensor_list = rocalGetOutputTensors(context);
        }
        py::list list;
        unsigned int size_of_tensor_list = output_tensor_list->size();
        for (uint i = 0; i < size_of_tensor_list; i++)
            list.append(output_tensor_list->at(i));
        return list;
    });
    m.def("getBoundingBoxCount", &rocalGetBoundingBoxCount);
    m.def("getImageLabels", [](RocalContext context) {
        rocalTensorList *labels = rocalGetImageLabels(context);
        return py::array(py::buffer_info(
            static_cast<int *>(labels->at(0)->buffer()),
            sizeof(int),
            py::format_descriptor<int>::format(),
            1,
            {labels->size()},
            {sizeof(int)}));
    });
    m.def("getBoundingBoxLabels", [](RocalContext context) {
        rocalTensorList *labels = rocalGetBoundingBoxLabel(context);
        py::list labels_list;
        py::array_t<int> labels_array;
        for (int i = 0; i < labels->size(); i++) {
            int *labels_buffer = static_cast<int *>(labels->at(i)->buffer());
            labels_array = py::array(py::buffer_info(
                static_cast<int *>(labels->at(i)->buffer()),
                sizeof(int),
                py::format_descriptor<int>::format(),
                1,
                {labels->at(i)->dims().at(0)},
                {sizeof(int)}));
            labels_list.append(labels_array);
        }
        return labels_list;
    });
    m.def("getBoundingBoxCords", [](RocalContext context) {
        rocalTensorList *boxes = rocalGetBoundingBoxCords(context);
        py::list boxes_list;
        py::array_t<float> boxes_array;
        for (int i = 0; i < boxes->size(); i++) {
            float *box_buffer = static_cast<float *>(boxes->at(i)->buffer());
            boxes_array = py::array(py::buffer_info(
                static_cast<float *>(boxes->at(i)->buffer()),
                sizeof(float),
                py::format_descriptor<float>::format(),
                1,
                {boxes->at(i)->dims().at(0) * 4},
                {sizeof(float)}));
            boxes_list.append(boxes_array);
        }
        return boxes_list;
    });
    m.def("getAsciiDatas", [](RocalContext context) {
        rocalListOfTensorList *ascii_sample_contents = rocalGetAsciiDatas(context);
        py::list ext_componenet_list;
        for(uint ext = 0; ext < ascii_sample_contents->size(); ext++) { // Number of components
            rocalTensorList *ext_ascii_values_batch = ascii_sample_contents->at(ext);
            py::list component_list;
            py::array_t<uint8_t> components_array;
            for (int i = 0; i < ext_ascii_values_batch->size(); i++) {
                if (ext_ascii_values_batch->at(i)->buffer() !=  nullptr) {
                components_array = py::array(py::buffer_info(
                                             static_cast<uint8_t *>(ext_ascii_values_batch->at(i)->buffer()),
                                             sizeof(uint8_t),
                                             py::format_descriptor<uint8_t>::format(),
                                             1,
                                             {ext_ascii_values_batch->at(i)->dims().at(0)},
                                             {sizeof(uint8_t)}));
                } else {
                        std::vector<size_t> shape = {0};  // Empty array with 0 elements
                        // Create an empty NumPy array of type uint8_t (unsigned byte)
                        py::array_t<uint8_t> empty_array(shape);
                        components_array = empty_array;
                }
                component_list.append(components_array);
            }
            ext_componenet_list.append(component_list);
        }
        return ext_componenet_list;
    });
    m.def("getMaskCount", [](RocalContext context, py::array_t<int> array) {
        auto buf = array.mutable_data();
        unsigned count = rocalGetMaskCount(context, buf);  // total number of polygons in complete batch
        return count;
    });
    m.def("getMaskCoordinates", [](RocalContext context, py::array_t<int> polygon_size, py::array_t<int> mask_count) {
        auto buf = polygon_size.request();
        int *polygon_size_ptr = static_cast<int *>(buf.ptr);
        // call pure C++ function
        rocalTensorList *mask_data = rocalGetMaskCoordinates(context, polygon_size_ptr);
        rocalTensorList *bbox_labels = rocalGetBoundingBoxLabel(context);
        py::list complete_list;
        int poly_cnt = 0;
        int prev_object_cnt = 0;
        auto mask_count_buf = mask_count.request();
        int *mask_count_ptr = static_cast<int *>(mask_count_buf.ptr);
        for (int i = 0; i < bbox_labels->size(); i++) {  // For each image in a batch, parse through the mask metadata buffers and convert them to polygons format
            float *mask_buffer = static_cast<float *>(mask_data->at(i)->buffer());
            py::list poly_batch_list;
            for (unsigned j = prev_object_cnt; j < bbox_labels->at(i)->dims().at(0) + prev_object_cnt; j++) {
                py::list polygons_buffer;
                for (int k = 0; k < mask_count_ptr[j]; k++) {
                    py::list coords_buffer;
                    for (int l = 0; l < polygon_size_ptr[poly_cnt]; l++)
                        coords_buffer.append(mask_buffer[l]);
                    mask_buffer += polygon_size_ptr[poly_cnt++];
                    polygons_buffer.append(coords_buffer);
                }
                poly_batch_list.append(polygons_buffer);
            }
            prev_object_cnt += bbox_labels->at(i)->dims().at(0);
            complete_list.append(poly_batch_list);
        }
        return complete_list;
    });
    m.def(
        "getMatchedIndices", [](RocalContext context) {
            rocalTensorList *matches = rocalGetMatchedIndices(context);
            return py::array(py::buffer_info(
                static_cast<int *>(matches->at(0)->buffer()),
                sizeof(int),
                py::format_descriptor<int>::format(),
                1,
                {matches->size() * matches->at(0)->dims().at(0)},
                {sizeof(int)}));
        },
        py::return_value_policy::reference);
    m.def("rocalGetEncodedBoxesAndLables", [](RocalContext context, uint batch_size, uint num_anchors) {
        auto vec_pair_labels_boxes = rocalGetEncodedBoxesAndLables(context, batch_size * num_anchors);
        auto labels_buf_ptr = static_cast<int *>(vec_pair_labels_boxes->at(0)->at(0)->buffer());
        auto bboxes_buf_ptr = static_cast<float *>(vec_pair_labels_boxes->at(1)->at(0)->buffer());

        py::array_t<int> labels_array = py::array_t<int>(py::buffer_info(
            labels_buf_ptr,
            sizeof(int),
            py::format_descriptor<int>::format(),
            2,
            {batch_size, num_anchors},
            {num_anchors * sizeof(int), sizeof(int)}));

        py::array_t<float> bboxes_array = py::array_t<float>(py::buffer_info(
            bboxes_buf_ptr,
            sizeof(float),
            py::format_descriptor<float>::format(),
            1,
            {batch_size * num_anchors * 4},
            {sizeof(float)}));
        return std::make_pair(labels_array, bboxes_array);
    });
    m.def("getOneHotEncodedLabels", &wrapper_one_hot_label_copy, py::return_value_policy::reference);
    // rocal_api_data_loaders.h
    ROCAL_DEF_OP(m, "cocoImageDecoderSlice", rocalJpegCOCOFileSourcePartial, "Reads file from the source given and decodes it according to the policy",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cocoImageDecoderSliceShard", rocalJpegCOCOFileSourcePartialSingleShard, "Reads file from the source given and decodes it according to the policy",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "imageDecoder", rocalJpegFileSource, "Reads file from the source given and decodes it according to the policy",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "imageDecoderShard", rocalJpegFileSourceSingleShard, "Reads file from the source given and decodes it according to the shard id and number of shards",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cocoImageDecoder", rocalJpegCOCOFileSource, "Reads file from the source given and decodes it according to the policy",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cocoImageDecoderShard", rocalJpegCOCOFileSourceSingleShard, "Reads file from the source given and decodes it according to the shard id and number of shards",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tfImageDecoder", rocalJpegTFRecordSource, "Reads file from the source given and decodes it according to the policy only for TFRecords",
          py::return_value_policy::reference);
#ifdef ROCAL_LMDB
    ROCAL_DEF_OP(m, "caffeImageDecoder", rocalJpegCaffeLMDBRecordSource, "Reads file from the source given and decodes it according to the policy",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "caffeImageDecoderShard", rocalJpegCaffeLMDBRecordSourceSingleShard, "Reads file from the source given and decodes it according to the shard id and number of shards",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "caffeImageDecoderPartialShard", rocalJpegCaffeLMDBRecordSourcePartialSingleShard, "Reads file from the source given and partially decodes it according to the shard id and number of shards",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "caffe2ImageDecoder", rocalJpegCaffe2LMDBRecordSource, "Reads file from the source given and decodes it according to the policy",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "caffe2ImageDecoderShard", rocalJpegCaffe2LMDBRecordSourceSingleShard, "Reads file from the source given and decodes it according to the shard id and number of shards",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "caffe2ImageDecoderPartialShard", rocalJpegCaffe2LMDBRecordSourcePartialSingleShard, "Reads file from the source given and partially decodes it according to the shard id and number of shards",
          py::return_value_policy::reference);
#endif
    ROCAL_DEF_OP(m, "fusedDecoderCrop", rocalFusedJpegCrop, "Reads file from the source and decodes them partially to output random crops",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "fusedDecoderCropShard", rocalFusedJpegCropSingleShard, "Reads file from the source and decodes them partially to output random crops",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tfImageDecoderRaw", rocalRawTFRecordSource, "Reads file from the source given and decodes it according to the policy only for TFRecords",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cifar10Decoder", rocalRawCIFAR10Source, "Reads file from the source given and decodes it according to the policy",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "videoDecoder", rocalVideoFileSource, "Reads videos from the source given and decodes it according to the policy only for videos as inputs",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "videoDecoderResize", rocalVideoFileResize, "Reads videos from the source given and decodes it according to the policy only for videos as inputs. Resizes the decoded frames to the dest width and height.",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "sequenceReader", rocalSequenceReader, "Creates JPEG image reader and decoder. Reads [Frames] sequences from a directory representing a collection of streams.",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "mxnetDecoder", rocalMXNetRecordSourceSingleShard, "Reads file from the source given and decodes it according to the policy only for mxnet records",
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "externalFileSource", rocalJpegExternalFileSource,
          py::return_value_policy::reference);
    m.def("externalSourceFeedInput", &wrapperRocalExternalSourceFeedInput,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "webdatasetSourceSingleShard", rocalWebDatasetSourceSingleShard, "Reads file from the source given and decodes it",
            py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "audioDecoderSingleShard", rocalAudioFileSourceSingleShard, "Reads file from the source given and decodes it",
            py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cifar10Reader", rocalRawCIFAR10SourceSingleShard, "Reads file from the source given and decodes it",
            py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "audioDecoder", rocalAudioFileSource, "Reads file from the source given and decodes it",
            py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "numpyReader", rocalNumpyFileSourceSingleShard, "Reads data from numpy files according to the shard id and number of shards",
          py::return_value_policy::reference);
    m.def("rocalResetLoaders", &rocalResetLoaders);
    m.def("videoMetaDataReader", &rocalCreateVideoLabelReader, py::return_value_policy::reference);
    // rocal_api_augmentation.h
    ROCAL_DEF_OP(m, "ssdRandomCrop", rocalSSDRandomCrop,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "resize", rocalResize,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "resizeMirrorNormalize", rocalResizeMirrorNormalize,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "resizeCropMirrorFixed", rocalResizeCropMirrorFixed,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cropResize", rocalCropResize,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "roiResize", rocalROIResize,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "randomResizedCrop", rocalRandomResizedCrop,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "copy", rocalCopy,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "nop", rocalNop,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "colorTwist", rocalColorTwist,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "colorTwistFixed", rocalColorTwistFixed,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cropMirrorNormalize", rocalCropMirrorNormalize,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "crop", rocalCrop,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cropFixed", rocalCropFixed,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "centerCropFixed", rocalCropCenterFixed,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "brightness", rocalBrightness,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "brightnessFixed", rocalBrightnessFixed,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "gammaCorrection", rocalGamma,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "rain", rocalRain,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "snow", rocalSnow,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "blur", rocalBlur,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "contrast", rocalContrast,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "flip", rocalFlip,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "jitter", rocalJitter,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "rotate", rocalRotate,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "hue", rocalHue,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "saturation", rocalSaturation,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "warpAffineFixed", rocalWarpAffineFixed,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "fog", rocalFog,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "fishEye", rocalFishEye,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "vignette", rocalVignette,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "snpNoise", rocalSnPNoise,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "gaussianNoise", rocalGaussianNoise,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "shotNoise", rocalShotNoise,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "water", rocalWater,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "lut", rocalLUT,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "posterize", rocalPosterize,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "solarize", rocalSolarize,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "jpegCompressionDistortion", rocalJpegCompressionDistortion,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "exposure", rocalExposure,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "pixelate", rocalPixelate,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "blend", rocalBlend,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "randomCrop", rocalRandomCrop,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "colorTemp", rocalColorTemp,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "colorJitter", rocalColorJitter,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "spatter", rocalSpatter,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "channelPermute", rocalChannelPermute,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "colorToGreyscale", rocalColorToGreyscale,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "lensCorrection", rocalLensCorrection,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "preEmphasisFilter", rocalPreEmphasisFilter, 
            py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "spectrogram", rocalSpectrogram,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "toDecibels", rocalToDecibels,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "resample", rocalResample,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "normalDistribution", rocalNormalDistribution,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "uniformDistribution", rocalUniformDistribution,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tensorMulScalar", rocalTensorMulScalar,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tensorAddTensor", rocalTensorAddTensor,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tensorSum", rocalTensorSum,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tensorMin", rocalTensorMin,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tensorMax", rocalTensorMax,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tensorMean", rocalTensorMean,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "tensorStdDev", rocalTensorStdDev,
          py::return_value_policy::reference);
    // The only graph-building entry point that does not return a tensor, so it gets its own
    // check rather than ROCAL_DEF_OP: on failure both tensors of the pair come back null.
    m.def(
        "nonSilentRegionDetection",
        [](RocalContext context, RocalTensor input, bool is_output, float cutoff_db,
           float reference_power, int reset_interval, int window_length) {
            std::string last_error = rocal_last_error(context);
            RocalNSROutput output = rocalNonSilentRegionDetection(context, input, is_output, cutoff_db,
                                                                 reference_power, reset_interval, window_length);
            if (output.anchor == nullptr || output.shape == nullptr)
                throw std::runtime_error(rocal_failure_message("nonSilentRegionDetection", context, last_error));
            return output;
        },
        py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "slice", rocalSlice,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "sliceFixed", rocalSliceFixed,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "normalize", rocalNormalize,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "melFilterBank", rocalMelFilterBank,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "transpose", rocalTranspose,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "log1p", rocalLog1p,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "pythonFunction", rocalPythonFunction,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "colorCast", rocalColorCast,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "gridMask", rocalGridMask,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "gaussianFilter", rocalGaussianFilter,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "medianFilter", rocalMedianFilter,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "nonLinearBlend", rocalNonLinearBlend,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "dilate", rocalDilate,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "erode", rocalErode,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "magnitude", rocalMagnitude,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "phase", rocalPhase,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "threshold", rocalThreshold,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "warpPerspective", rocalWarpPerspective,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "remap", rocalRemap,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "cropAndPatch", rocalCropAndPatch,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "bitwiseOps", rocalBitwiseOps,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "erase", rocalErase,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "ricap", rocalRicap,
          py::return_value_policy::reference);
    ROCAL_DEF_OP(m, "log", rocalLog,
          py::return_value_policy::reference);
}
}  // namespace rocal
