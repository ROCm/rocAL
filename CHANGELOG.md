# Changelog for rocAL

Full documentation for rocLibrary is available at [https://rocm.docs.amd.com/projects/rocAL/](https://rocm.docs.amd.com/projects/rocAL/en/latest/).

## (Unreleased) rocAL 2.6.0

### Added
* Multi-version python `.so` build support for rocal pybind. Supports python 3.9, 3.10, 3.11, 3.12, 3.13 and 3.14
* Adds support for pipeline checkpointing in rocAL.
* Adds hipFile support in rocAL numpy reader
* Adds support for voxel augmentations, random object bbox and ROI random cropping in rocAL.
* Adds `rocalGetOutputByteSize()`, which returns the size of an output batch in bytes as required by `rocalCopyToOutput()`.
* Support for `gfx1250-strict` and `gfx1251`

### Removed
* OpenCV is no longer a dependency. It has been removed from the core library, build, setup script, and C++ tests.
* Removed building wheels for python.
* `PipelineSerializer` class to implement pipeline serialization functionality in rocAL.
* Python function execution support in rocAL.
* Serialization test to validate pipeline serialization functionality.
* Python support and example to test serialization.
* Introduce `NodeFactory` for dynamic node registration and creation.

### Changes
* The FFmpeg and rocDecode video decoders are now built as a runtime plugin, `librocal_video_plugin.so.2`, instead of being compiled into `librocal.so`. `ROCAL_VIDEO_PLUGIN` is ON by default. The plugin is loaded on the first video call from the directory of `librocal.so`, then from `ROCM_PATH/lib`. A deployment that ships only `librocal.so` must install the plugin beside it, or build with `-DROCAL_VIDEO_PLUGIN=OFF` to keep the single-library layout.
* The PythonFunction operator (`fn.python_function`) is disabled by default. It embedded the CPython C-API in `librocal.so`, which left the core library with unresolved `Py*` symbols and unusable from C/C++ applications. It can be re-enabled with `-DROCAL_PYTHON_FUNCTION=ON`, which reintroduces that limitation.
* Optimized data distribution for the rocJPEG backend to improve multi-threaded decode throughput.
* LMDB is now an optional dependency. When liblmdb is present at configure time, rocAL builds with Caffe/Caffe2 LMDB reader support; otherwise it builds without it.
* Changes build instructions to omit building of wheels.
* Adds new public APIs rocalSerialize(), rocalGetSerializedString(), and rocalDeserialize() for serializing and deserializing pipelines.
* Add support to store the pipeline and introduce template-based serialization functions for different parameter types to convert to protobuf format.
* Update EnumRegistry to support enum value lookup by type name.
* Adds new method in Argument class for type-safe value retrieval of arguments.
* `RocalPipelineParams` struct to represent pipeline configuration parameters used during serialization and deserialization.
* The `Phase`, Bitwise AND/OR/XOR and `ResizeCropMirror` unit test cases are disabled, pending a fix to the RPP bilinear sampler they depend on.
* The `WarpPerspective` unit test case's host backend is disabled, pending a fix to a known RPP perspective-divide defect that blackens in-bounds output under a genuine-perspective matrix.
* The `Remap` unit test case's hip+gray combination is disabled, pending the same RPP bilinear sampler fix.

### Resolved issues
* Resolve the off-by-one in `rocalGetOneHotImageLabels()`, which encoded the 0 based labels the readers produce as the wrong class.
* Resolve a crash in the TurboJPEG decoder when a source image is more than eight times larger than the requested decode size.
* Resolve a memory leak and a process abort on TurboJPEG decode failures.
* Resolve the cpp_api tests linking every OpenCV module, which segfaulted before `main()` on a second protobuf and failed to link at all against an OpenCV built without `highgui`.
* Resolve `rocalCopyToOutput()` reporting success on an output size mismatch, which let the `Log` augmentation auto-pass the pixel comparison instead of being checked against a golden.
* Resolve a `TypeError` from `fn.decoders.image_random_crop` on the file, COCO, Caffe, and Caffe2 readers, whose branches omitted `dec_type` and called the decoder binding one argument short.
* Resolve the rocJPEG decoders calling `exit(1)` on a rocJPEG or HIP failure, which ended the process with no error the caller could handle.
* Resolve a decode failure on the loader thread calling `std::terminate()`, and a second release of an already released pipeline, instead of reporting the error to the caller.
* Resolve a pipeline failure reaching Python as an empty iteration, which was indistinguishable from the end of an epoch, instead of raising the reported error.
* Resolve a heap buffer overrun in the raw TFRecord reader, which copied the whole record into the loader's output slot without honouring its capacity.
* Resolve a segfault in `rocalRelease()` on box encoder pipelines, where the labels and bounding box tensor lists were reachable from two tensor list vectors and every tensor in them was deleted twice.
* Resolve a failing operator in Python: inputs are now validated before the operator is added to the graph, and the call raises a `RuntimeError` naming the operator.
* Resolve a rejected operator being left in the graph, along with its output tensor, for `build()` to create.
* Resolve `rocalVideoFileResize()` and `rocalVideoFileResizeSingleShard()` returning a null tensor on success when the frames are decoded at their native size.
* Resolve the current pipeline being tracked process-wide, which built operators into the wrong graph when pipelines were nested or built from several threads; it is now per thread and readable through `Pipeline.current()`.
* Resolve a graph verification failure in `Pipeline.build()` by raising a `RuntimeError` instead of exiting with status 0.
* Resolve `fn.readers.tfrecord()` exiting with status 0 on an incomplete feature key map by raising a `ValueError` naming the missing keys.
* Resolve `fn.color_jitter` being accepted on a GPU pipeline, where it has no kernel, instead of failing at the call.
* Resolve one-hot encoded labels failing on GPU pipelines in the generic, JAX and TensorFlow iterators, which asked `rocalGetOneHotImageLabels()` to copy into a host numpy buffer as if it were device memory.
* Resolve a segmentation fault in the file reader when a folder exists but contains no supported images. The reader now raises an error naming the folder.
* Resolve Caffe and Caffe2 LMDB reads rewriting `lock.mdb`, and failing when `lock.mdb` cannot be created or opened for writing. Those environments are now opened with `MDB_RDONLY | MDB_NOLOCK`.
* Resolve a `TypeError` from the tensor based API `fn.erase` documents, which has no implementation to call.
* Resolve `CHECK_LMDB_RETURN_STATUS` running a failing LMDB call a second time and reporting that second result. The macro now stores the return code and reports the first failure.
* Resolve `rocalCopyToOutput()` reporting success at the end of the data, where it leaves the caller's buffer untouched.
* Resolve the `unit_tests` numpy cases sizing their buffer from the color format, which counts one channel for a three channel batch.
* Resolve a `TypeError` from `fn.decoders.image_raw`, which called the decoder binding one argument short on every TFRecord pipeline.
* Resolve the raw TFRecord source reporting success while discarding part of each record, by failing when a record does not fit the output slot.
* Resolve a process abort when a metadata getter is called before the output copy, by making the getters wait for the current batch instead of reporting it as never loaded.
* Resolve a segmentation fault in the CIFAR-10 reader on a folder holding no `data_batch_*` files, by raising an error naming the folder and the prefix instead of indexing an empty file list.
* Resolve CPU pipelines aborting on a host with no GPU, where the output thread selected a HIP device whatever the pipeline's affinity.
* Resolve a segmentation fault in `rocalSetOutputs()` when an augmentation that rejected its input returns a null tensor, by reporting the error instead of setting any output.
* Resolve an out-of-bounds read in the COCO, NumPy, TFRecord, Caffe LMDB, Caffe2 LMDB, MXNet RecordIO, and WebDataset readers when a path exists but holds nothing the reader accepts. Each reader now raises an error naming that path.
* Resolve the TFRecord reader passing directories to the record parser. The scan now skips anything that is not a regular file, so an empty subdirectory no longer fails a directory that also holds records, and a root whose only child is an empty subdirectory raises the empty-scan error.
* Resolve the Caffe and Caffe2 LMDB readers passing uninitialized LMDB handles to cleanup when creation fails before the read environment is opened.
* Resolve readers skipping image files that are symbolic links. A labelled folder of links crashed while the pipeline was built in Python and failed the label lookup in C++. The readers now keep a link whose target is a regular file.
* Resolve every audio augmentation failing at `rocalVerify()` with `Invalid layout` when vx_rpp was built without audio kernels, by building without audio support in that case and rejecting the audio operators where they are called, with the reason. Needs vx_rpp 3.3.3 or later, which reports whether it has audio.
* Resolve a heap over-read in the MXNet RecordIO reader when a record's length is shorter than the 24-byte header or longer than the bytes just read. The reader now rejects that record with an error naming the length and the number of bytes read. The MXNet label reader rejects a record shorter than the header, and a record with no image data raises an error instead of hanging the loader. `rocalCreateMXNetReader()` reports a label reader error through `rocalGetStatus()` instead of terminating the process, and `fn.readers.mxnet` raises it as a `RuntimeError`.
* Document that the output of `rocalNop()` and `fn.nop()` is undefined rather than a copy of the input, so that `rocalCopy()` and `fn.copy()` are used where the data matters.
* Resolve the `audio_tests` segmentation fault at process exit when `rocalVerify()` fails, by releasing the context before returning instead of leaving the loader threads still decoding.
* Resolve a second `rocalResetLoaders()` call, with no `rocalRun()` between the two, starting the next epoch part way through the dataset. The readers do not roll their read pointer back over samples that were prefetched but never returned, so the second reset dropped the prefetched batches while leaving the pointer past them. Every epoch after the first skipped as many samples as the last batch was padded by and returned the padding sample in their place. A reset with no run since the previous one is now a no-op. This affected `ROCALClassificationIterator` and `ROCALGenericIterator` in the PyTorch plugin, which reset in `__next__` and again in `reset()`.
* Resolve `rocalResetLoaders()` after a partly consumed epoch causing every later epoch to start part way through the dataset. The loaders prefetch ahead of the caller, and a reset discarded the prefetched batches without moving the reader past them, so each later epoch skipped those samples and returned the last sample in their place, with the row count unchanged and no error. The image loader now moves the reader past the unread part of the epoch before resetting, so the next epoch starts where a finished epoch would. This affected `ROCALClassificationIterator` and `ROCALGenericIterator` in the PyTorch and generic plugins whenever a loop left an epoch early, for example with a fixed number of steps per epoch or early stopping. The CIFAR-10, numpy, audio and video loaders still behave this way. Under `LAST_BATCH_DROP`, the file-list reader also skipped a batch on every reset even when the shard divided evenly and nothing had been dropped; it now skips only when a batch was actually dropped. A pipeline checkpoint now also saves the number of samples read in the epoch, so a reset after `restore_checkpoint()` skips the correct number of samples and the remaining image count after a restore follows from it. A checkpoint written by an earlier build has no such count; it is derived from the file index. With internal sharding (`internal_shard_count` greater than 1), a checkpoint restores the state of one internal loader into all of them, so the restore guarantee holds for a single internal shard.
* Resolve a video decoder that fails to initialize being reported only in the log. The pipeline went on to build, and the first batch sent undecoded frames with a zero region of interest to the graph, faulting the GPU in the RPP resize kernel. The failure now names the file and is raised from `build()`, and a sequence that decodes no frames is reported from the batch that contains it instead of being passed on.

### Known Issues
* Package installation on SLES requires manually installing `TurboJPEG`.

## rocAL 2.5.0 for ROCm 7.2.0

### Added
* `EnumRegistry` to register all the enums present in rocAL.
* `Argument` class which stores the value and type of each argument in the Node.
* Support to store the arguments in the Node class.
* `PipelineOperator` class to represent operators in the pipeline with metadata.

### Changes
* OpenCL backend support - deprecated
* CXX Compiler: AMDClang++ - Use compiler core location `${ROCM_PATH}/lib/llvm/bin`
* Refactor external enum usage in rocAL, to maintain separation between external and internal enums.
* Introduced the following enums ResizeScalingMode, ResizeInterpolationType, MelScaleFormula, AudioBorderType, OutOfBoundsPolicy in commons.h.
* Adds support to track operators in MasterGraph with unique naming.

### Resolved issues
* Use HIP memory for fused crop rocjpeg decoder
* Resolve an issue in numpy loader where ROI is updated incorrectly
* Resolve an issue in CropResize node where crop_w and crop_h values were not correctly updated

### Known issues
* Package installation on SLES requires manually installing `TurboJPEG`.
* Package installation on CentOS, RedHat, and SLES requires manually installing the `FFMPEG Dev` package.

## rocAL 2.4.0 for ROCm 7.1.0

### Added
* Added JAX iterator support in rocAL
* rocJPEG - Fused Crop decoding support

### Changes
* CropResize - updates and fixes
* Packaging - Remove Meta Package dependency for HIP

### Resolved issues
* OpenMP - dependency linking errors resolved
* Bugfix - memory leaks in rocAL

### Known issues
* Package installation on SLES requires manually installing `TurboJPEG`.
* Package installation on CentOS, RedHat, and SLES requires manually installing the `FFMPEG Dev` package.

## rocAL 2.3.0 for ROCm 7.0.0

### Added
* Extended support to rocAL's video decoder to use rocDecode hardware decoder
* Setup - installs rocdecode dev packages for Ubuntu, RedHat, and SLES
* Setup - installs turbojpeg dev package for Ubuntu and Redhat
* rocAL's image decoder has been extended to support the rocJPEG hardware decoder
* Added numpy reader support for reading npy files in rocAL
* Added test case for numpy reader in C++ and python tests

### Resolved issues
* `TurboJPEG` no longer needs to be installed manually. It is now installed by the package installer.
* Hardware decode no longer requires that ROCm be installed with the `graphics` usecase

### Known issues
* Package installation on SLES requires manually installing `TurboJPEG`.
* Package installation on CentOS, RedHat, and SLES requires manually installing the `FFMPEG Dev` package.

### Upcoming changes
* rocJPEG support for JPEG decode

## rocAL 2.2.0 for ROCm 6.4.0

### Changed

* AMD Clang is now the default CXX and C compiler.

### Known issues

* The package installation requires manually installing `TurboJPEG`
* Package installation on CentOS, RedHat, SLES requires manually installing the `FFMPEG Dev` package.
* Hardware decode requires installing ROCm with the `graphics` usecase

## rocAL 2.1.0 for ROCm 6.3.0

### Added

* rocAL Pybind support for package installation has been added. To use the rocAL python module, set the `PYTHONPATH`: `export PYTHONPATH=/opt/rocm/lib:$PYTHONPATH`
* Last batch policy, pad last batch, stick to shard, and shard size support have been added for the coco, caffe, caffe2, mxnet, tf, and cifar10 image readers.

### Changed

* rocdecode installation disabled when running the setup script.

### Removed

* rocDecode dependencies for package install has been removed.

### Optimizations

* CTest has been updated.

### Resolved issues

* Test failures have been fixed

### Known issues

* The package installation requires the manual installation of `TurboJPEG` and `RapidJSON`.
* CentOS/RedHat/SLES requires additional the manual installation of the `FFMPEG Dev` package.
* Hardware decode requires installing ROCm with the `graphics` usecase.

### Upcoming changes

* Optimized audio augmentations support

## rocAL 2.0.0 for ROCm 6.2.1

### Changes

* The new version of rocAL introduces many new features, but does not modify any of the existing public API functions.However, the version number was incremented from 1.3 to 2.0.
  Applications linked to version 1.3 must be recompiled to link against version 2.0.
* Added development and test packages.
* Added C++ rocAL audio unit test and Python script to run and compare the outputs.
* Added Python support for audio decoders.
* Added Pytorch iterator for audio.
* Added Python audio unit test and support to verify outputs.
* Added rocDecode for HW decode.
* Added support for:
  * Audio loader and decoder, which uses libsndfile library to decode wav files
  * Audio augmentation - PreEmphasis filter, Spectrogram, ToDecibels, Resample, NonSilentRegionDetection. MelFilterBank
  * Generic augmentation - Slice, Normalize
  * Reading from file lists in file reader
  * Downmixing audio channels during decoding
  * TensorTensorAdd and TensorScalarMultiply operations
  * Uniform and Normal distribution nodes
* Image to tensor updates
* ROCm install - use case graphics removed

### Known issues

* Dependencies are not installed with the rocAL package installer. Dependencies must be installed with the prerequisite setup script provided. See the [rocAL README on GitHub](https://github.com/ROCm/rocAL/blob/docs/6.2.1/README.md#prerequisites-setup-script) for details.

## rocAL 1.0.0

### Added

* rocAL Tests

### Optimizations

* Image augmentations

### Changed

* Deps

### Fixed

* minor issues

### Tested Configurations

* Linux distribution
  * Ubuntu - `20.04` / `22.04`
* ROCm: rocm-core - `6.0.60002-1`
* Protobuf - [V3.12.4](https://github.com/protocolbuffers/protobuf/releases/tag/v3.12.4)
* OpenCV - [4.6.0](https://github.com/opencv/opencv/releases/tag/4.6.0)
* RPP - [1.4.0](https://github.com/ROCms/rpp/releases/tag/1.4.0)
* FFMPEG - [n4.4.2](https://github.com/FFmpeg/FFmpeg/releases/tag/n4.4.2)
* MIVisionX - [master](https://github.com/ROCm/MIVisionX)
* Dependencies for all the above packages
* rocAL Setup Script - `V1.0.2`

### Known issues

* Requires custom version of libturbo-JPEG