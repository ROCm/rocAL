# rocAL functions with zero hits in the CPU+HIP union

Total: 411. Lines: see report/coverage-union.txt. Not claimed as 100% function coverage.

| File | Functions | Reason |
|---|---|---|
| rocAL/include/meta_data/meta_data.h | 51 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL_pybind/rocal_pybind.cpp | 44 | pybind bindings needing torch/framework objects or unreachable binding lambdas |
| rocAL/include/pipeline/enum_registry.h | 17 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/pipeline/tensor.h | 13 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/parameters/parameter_random.h | 11 | parameter header inline members not reachable via the public API |
| rocAL/include/readers/image/image_reader.h | 11 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/source/readers/image/numpy_data_reader.cpp | 10 | hipFile GPU-direct I/O path: hipFile faults (hipError 700) on this machine |
| rocAL/include/parameters/parameter_simple.h | 8 | parameter header inline members not reachable via the public API |
| rocAL/include/augmentations/node_ssd_random_crop.h | 7 | SSD random-crop meta node: registration is commented out in rocal_api_augmentation.cpp, dead code |
| rocAL/include/meta_data/lookahead_parser.h | 7 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/meta_data/randombboxcrop_meta_data.h | 7 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/source/pipeline/pipeline_serializer.cpp | 7 | needs Python external source / only brightness registered in serializer registry |
| rocAL/include/parameters/parameter_crop.h | 6 | parameter header inline members not reachable via the public API |
| rocAL/source/meta_data/randombboxcrop_reader.cpp | 6 | crop-driven RandomBBoxCrop path only reachable with fused crop decoder on rocJPEG |
| rocAL/source/readers/image/external_source_reader.cpp | 6 | needs Python external source / only brightness registered in serializer registry |
| rocAL/include/decoders/image/rocjpeg_decoder.h | 5 | HIP-only hardware decoder (rocJPEG/rocDecode); not usable/enabled in this build environment |
| rocAL/include/meta_data/meta_data_reader.h | 5 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/source/parameters/parameter_factory.cpp | 5 | parameter header inline members not reachable via the public API |
| rocAL/source/pipeline/master_graph.cpp | 5 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/augmentations/geometry_augmentations/node_random_crop.h | 4 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/decoders/image/decoder.h | 4 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/loaders/loader_module.h | 4 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/meta_data/mxnet_meta_data_reader.h | 4 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/meta_data/randombboxcrop_meta_data_reader.h | 4 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/parameters/parameter.h | 4 | parameter header inline members not reachable via the public API |
| rocAL/include/pipeline/node.h | 4 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/source/loaders/image/cifar10_loader.cpp | 4 | not reachable through the public API with available data/hardware (to be reviewed) |
| plugins/video/source/register.cpp | 3 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/include/decoders/image/rocjpeg_fused_crop_decoder.h | 3 | HIP-only hardware decoder (rocJPEG/rocDecode); not usable/enabled in this build environment |
| rocAL/include/decoders/image/turbo_jpeg_decoder.h | 3 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/meta_data/meta_node_ssd_random_crop.h | 3 | SSD random-crop meta node: registration is commented out in rocal_api_augmentation.cpp, dead code |
| rocAL/include/meta_data/tf_meta_data_reader.h | 3 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/pipeline/argument.h | 3 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/pipeline/content_hash.h | 3 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/pipeline/master_graph.h | 3 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/pipeline/tensor.cpp | 3 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/augmentations/geometry_augmentations/node_crop.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/audio/node_audio_loader.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/audio/node_audio_loader_single_shard.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/node_cifar10_loader.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/node_cifar10_loader_single_shard.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/node_fused_jpeg_crop.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/node_fused_jpeg_crop_single_shard.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/node_image_loader.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/node_image_loader_single_shard.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/node_numpy_loader.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/node_numpy_loader_single_shard.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/video/node_video_loader.h | 2 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/include/loaders/video/node_video_loader_single_shard.h | 2 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/include/loaders/video/video_loader.h | 2 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/include/loaders/video/video_loader_sharded.h | 2 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/include/meta_data/caffe2_meta_data_reader.h | 2 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/meta_data/caffe2_meta_data_reader_detection.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/meta_data/caffe_meta_data_reader.h | 2 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/meta_data/caffe_meta_data_reader_detection.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/meta_data/cifar10_meta_data_reader.h | 2 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/meta_data/coco_meta_data_reader_key_points.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/meta_data/label_reader_folders.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/meta_data/randombboxcrop_reader.h | 2 | crop-driven RandomBBoxCrop path only reachable with fused crop decoder on rocJPEG |
| rocAL/include/meta_data/text_file_meta_data_reader.h | 2 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/meta_data/tf_meta_data_reader_detection.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/parameters/parameter_random_crop.h | 2 | parameter header inline members not reachable via the public API |
| rocAL/include/pipeline/timing_debug.h | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/decoders/image/rocjpeg_decoder.cpp | 2 | HIP-only hardware decoder (rocJPEG/rocDecode); not usable/enabled in this build environment |
| rocAL/source/decoders/image/rocjpeg_fused_crop_decoder.cpp | 2 | HIP-only hardware decoder (rocJPEG/rocDecode); not usable/enabled in this build environment |
| rocAL/source/loaders/image/image_read_and_decode.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/caffe2_meta_data_reader.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/caffe2_meta_data_reader_detection.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/caffe_meta_data_reader.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/caffe_meta_data_reader_detection.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/cifar10_meta_data_reader.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/coco_meta_data_reader.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/label_reader_folders.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/meta_node_ssd_random_crop.cpp | 2 | SSD random-crop meta node: registration is commented out in rocal_api_augmentation.cpp, dead code |
| rocAL/source/meta_data/mxnet_meta_data_reader.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/tf_meta_data_reader.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/tf_meta_data_reader_detection.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/video_label_reader.cpp | 2 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/source/readers/image/coco_meta_data_reader_key_points.cpp | 2 | not reachable through the public API with available data/hardware (to be reviewed) |
| plugins/video/include/rocal_video_plugin/rocdec_video_decoder.h | 1 | HIP-only hardware decoder (rocJPEG/rocDecode); not usable/enabled in this build environment |
| rocAL/include/api/rocal_api_types.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/augmentations/geometry_augmentations/node_flip.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/decoders/image/fused_crop_decoder.h | 1 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/loaders/audio/audio_loader.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/audio/audio_loader_sharded.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/cifar10_loader.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/cifar10_loader_sharded.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/image_read_and_decode.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/numpy_loader.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/loaders/image/numpy_loader_sharded.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/meta_data/coco_meta_data_reader.h | 1 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/meta_data/meta_node_resize.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/meta_data/video_label_reader.h | 1 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/include/parameters/parameter_random_crop_decoder.h | 1 | header virtual default stubs / unused inline members / template instantiations not reachable via the public API |
| rocAL/include/pipeline/node_factory.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/pipeline/pipeline_operator.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/pipeline/ring_buffer.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/readers/image/cifar10_data_reader.h | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/include/readers/image/external_source_reader.h | 1 | needs Python external source / only brightness registered in serializer registry |
| rocAL/include/readers/image/numpy_data_reader.h | 1 | hipFile GPU-direct I/O path: hipFile faults (hipError 700) on this machine |
| rocAL/include/readers/video/video_file_source_reader.h | 1 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/source/api/rocal_api_meta_data.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/decoders/libjpeg/libjpeg_extra.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/loaders/audio/audio_loader.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/loaders/audio/audio_loader_sharded.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/loaders/audio/audio_read_and_decode.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/loaders/circular_buffer.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/loaders/image/cifar10_loader_sharded.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/meta_data/text_file_meta_data_reader.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/pipeline/ring_buffer.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/readers/image/mxnet_recordio_reader.cpp | 1 | not reachable through the public API with available data/hardware (to be reviewed) |
| rocAL/source/readers/video/sequence_file_source_reader.cpp | 1 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/source/readers/video/video_file_source_reader.cpp | 1 | video plugin registrar/decoder variants (rocDecode) not available |
| rocAL/source/readers/video/video_properties.cpp | 1 | video plugin registrar/decoder variants (rocDecode) not available |
