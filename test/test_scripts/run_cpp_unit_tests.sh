#!/bin/bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Phase 0 of the rocAL test-suite revamp: a fail-fast, non-invasive sibling of
# tests/cpp_api/unit_tests/testAllScripts.sh.
#
# This script does NOT modify tests/cpp_api/unit_tests/ in any way -- it builds the
# unmodified unit_tests.cpp/CMakeLists.txt from that directory into a private build
# directory here, and runs the exact same invocation matrix, with three differences:
#
#   1. `set -e -o pipefail` -- a build failure, a crashed unit_tests invocation, or any
#      other non-zero exit now aborts the script loudly instead of being silently
#      swallowed until the final comparator call reports a confusing, indirect failure.
#   2. The final comparison call uses test/common/image_comparison.py instead of
#      tests/cpp_api/unit_tests/pixel_comparison/image_comparison.py -- the new
#      comparator has no name-based auto-pass and uses the explicit skip list in
#      test/common/skip_list.py instead (see that file for exactly which cases are
#      skipped and why).
#   3. The five op groups that testAllScripts.sh fully comments out (ResizeCropMirror,
#      Phase, BitwiseAnd/Or/Xor, Remap, WarpPerspective-on-host) are re-enabled here so
#      they actually execute. Their expected-to-fail verdicts are handled by the skip
#      list, not by never running them -- see test/README.md "Validation" for the real
#      local re-run that confirmed each is still blocked by an open upstream RPP defect.
#   4. Every invocation goes through run_unit_test() (defined below) instead of calling
#      ./unit_tests directly. unit_tests.cpp (left unmodified) deliberately rejects a
#      specific set of test_case/reader_type combinations when rgb=0, printing
#      "Not a valid option! Exiting!" and returning -1 -- a legitimate "not applicable"
#      exit, not a crash. Under plain `set -e`, that non-zero exit would abort this
#      entire script at the first such combination (e.g. test_case 64, "ColorCastRandom",
#      at rgb=0) long before the loop -- let alone the comparator -- ever completes.
#      run_unit_test() mirrors that exact guard and skips only those specific
#      combinations without weakening `set -e` for any other, genuine failure.

set -e -o pipefail

cwd="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
unit_tests_src="$cwd/../../tests/cpp_api/unit_tests"
comparator="$cwd/../common/image_comparison.py"

if [ -w "$cwd" ]; then
    build_dir="$cwd/build"
    rm -rf "$build_dir"
    mkdir "$build_dir"
else
    build_dir="$(mktemp -d -t rocal_unit_test_build.XXXXXX)"
    echo "NOTE: $cwd is not writable; building in $build_dir instead."
fi
cd "$build_dir"
cmake "$unit_tests_src"
make -j"$(nproc)"

if [[ $ROCAL_DATA_PATH == "" ]]
then
    echo "Need to export ROCAL_DATA_PATH"
    exit
fi

# Path to inputs and outputs
image_path=${ROCAL_DATA_PATH}/rocal_data/coco/coco_10_img/images/
coco_detection_path=${ROCAL_DATA_PATH}/rocal_data/coco/coco_10_img/images/
coco_keypoints_path=${ROCAL_DATA_PATH}/rocal_data/coco/coco_10_img_keypoints/person_keypoints_10images_val2017/
tf_classification_path=${ROCAL_DATA_PATH}/rocal_data/tf/classification/
tf_detection_path=${ROCAL_DATA_PATH}/rocal_data/tf/detection/
tf_raw_classification_path=${ROCAL_DATA_PATH}/rocal_data/tf/raw/
caffe_classification_path=${ROCAL_DATA_PATH}/rocal_data/caffe/classification/
caffe_detection_path=${ROCAL_DATA_PATH}/rocal_data/caffe/detection/
caffe2_classification_path=${ROCAL_DATA_PATH}/rocal_data/caffe2/classification/
caffe2_detection_path=${ROCAL_DATA_PATH}/rocal_data/caffe2/detection/
mxnet_path=${ROCAL_DATA_PATH}/rocal_data/mxnet/
output_path=../rocal_unittest_output_folder_$(date +%Y-%m-%d_%H-%M-%S)/
golden_output_path=${ROCAL_DATA_PATH}/rocal_data/GoldenOutputsTensor/
webdataset_tar_path=${ROCAL_DATA_PATH}/rocal_data/web_dataset/tar_file/
numpy_data_path=${ROCAL_DATA_PATH}/rocal_data/numpy/

display=0
device=0
width=416
height=416
device_name="host"
rgb_name=("gray" "rgb")
rgb=1
dev_start=0
dev_end=1
rgb_start=0
rgb_end=1
memcpy_backend=0
output_layout=0
reverse_channels=0

if [ "$#" -gt 0 ]; then
    if [ "$1" -eq 0 ]; then # For only HOST backend
        dev_start=0
        dev_end=0
    elif [ "$1" -eq 1 ]; then # For only HIP backend
        dev_start=1
        dev_end=1
    elif [ "$1" -eq 2 ]; then # For both HOST and HIP backend
        dev_start=0
        dev_end=1
    fi
fi

if [ "$#" -gt 1 ]; then
    if [ "$2" -eq 0 ]; then # For only Greyscale inputs
        rgb_start=0
        rgb_end=0
    elif [ "$2" -eq 1 ]; then # For only RGB inputs
        rgb_start=1
        rgb_end=1
    elif [ "$2" -eq 2 ]; then # For both RGB and Greyscale inputs
        rgb_start=0
        rgb_end=1
    fi
fi

mkdir "$output_path"

# Mirrors unit_tests.cpp's own two deliberate guards (left unmodified there, both
# printing "Not a valid option! Exiting!" and returning -1 before any real test runs):
#   1. test_case/reader_type in the sets below are rejected when rgb=0.
#   2. test_case 93/94 (ColorJitter(Random)) are rejected when gpu=1 (HIP-only input
#      format restriction; ColorJitter is HOST-only), independent of rgb.
# Both are intentional "not applicable" exits, not crashes -- so skip exactly these
# combinations ourselves rather than let `set -e` treat them as a failure.
# Argument positions match ./unit_tests's own CLI: $1=reader_type $6=test_case $7=gpu $8=rgb
run_unit_test() {
    local reader_type=$1 test_case=$6 gpu=$7 rgb=$8
    if [[ $rgb -eq 0 ]]; then
        case $test_case in
            48|49|50|21|22|24|16|43|64|65|93|94|97|105)
                echo "SKIP (unit_tests.cpp rejects this combo for rgb=0): $*"
                return 0 ;;
        esac
        case $reader_type in
            13|21|27|28)
                echo "SKIP (unit_tests.cpp rejects this combo for rgb=0): $*"
                return 0 ;;
        esac
    fi
    if [[ $gpu -eq 1 ]]; then
        case $test_case in
            93|94)
                echo "SKIP (unit_tests.cpp rejects ColorJitter(Random) on gpu=1): $*"
                return 0 ;;
        esac
    fi
    ./unit_tests "$@"
}

for ((device=dev_start;device<=dev_end;device++))
do
    if [ $device -eq 1 ]
    then
        device_name="hip"
        echo "Running HIP Backend..."
    else
        echo "Running HOST Backend..."
    fi
    for ((rgb=rgb_start;rgb<=rgb_end;rgb++))
    do
        # FileSource Reader
        run_unit_test 0 "$image_path" "${output_path}LensCorrection_${rgb_name[$rgb]}_${device_name}" $width $height 18 $device $rgb 0 $display
        run_unit_test 0 "$image_path" "${output_path}Exposure_${rgb_name[$rgb]}_${device_name}" $width $height 46 $device $rgb 0 $display
        run_unit_test 0 "$image_path" "${output_path}Flip_${rgb_name[$rgb]}_${device_name}" $width $height 47 $device $rgb 0 $display

        # FileSource Reader + partial decoder
        run_unit_test 1 "$image_path" "${output_path}Snow_${rgb_name[$rgb]}_${device_name}_FileReader_partial" $width $height 41 $device $rgb 0 $display
        run_unit_test 1 "$image_path" "${output_path}Rain_${rgb_name[$rgb]}_${device_name}_FileReader_partial" $width $height 42 $device $rgb 0 $display
        run_unit_test 1 "$image_path" "${output_path}SNPNoise_${rgb_name[$rgb]}_${device_name}_FileReader_partial" $width $height 40 $device $rgb 0 $display

        # coco detection
        run_unit_test 2 "$coco_detection_path" "${output_path}Gamma_${rgb_name[$rgb]}_${device_name}" $width $height 33 $device $rgb 0 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Contrast_${rgb_name[$rgb]}_${device_name}" $width $height 34 $device $rgb 0 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Vignette_${rgb_name[$rgb]}_${device_name}" $width $height 38 $device $rgb 0 $display

        # coco detection + partial decoder
        run_unit_test 3 "$coco_detection_path" "${output_path}Snow_${rgb_name[$rgb]}_${device_name}_coco_partial" $width $height 41 $device $rgb 0 $display
        run_unit_test 3 "$coco_detection_path" "${output_path}Rain_${rgb_name[$rgb]}_${device_name}_coco_partial" $width $height 42 $device $rgb 0 $display
        run_unit_test 3 "$coco_detection_path" "${output_path}SNPNoise_${rgb_name[$rgb]}_${device_name}_coco_partial" $width $height 40 $device $rgb 0 $display

        # tf classification
        run_unit_test 4 "$tf_classification_path" "${output_path}Hue_${rgb_name[$rgb]}_${device_name}" $width $height 48 $device $rgb 0 $display
        run_unit_test 4 "$tf_classification_path" "${output_path}Saturation_${rgb_name[$rgb]}_${device_name}" $width $height 49 $device $rgb 0 $display
        run_unit_test 4 "$tf_classification_path" "${output_path}ColorTwist_${rgb_name[$rgb]}_${device_name}" $width $height 50 $device $rgb 0 $display

        # tf detection
        run_unit_test 5 "$tf_detection_path" "${output_path}SNPNoise_${rgb_name[$rgb]}_${device_name}" $width $height 40 $device $rgb 0 $display
        run_unit_test 5 "$tf_detection_path" "${output_path}ColorTemp_${rgb_name[$rgb]}_${device_name}" $width $height 43 $device $rgb 0 $display
        run_unit_test 5 "$tf_detection_path" "${output_path}Fog_${rgb_name[$rgb]}_${device_name}" $width $height 44 $device $rgb 0 $display

        # caffe classification
        run_unit_test 6 "$caffe_classification_path" "${output_path}Rotate_${rgb_name[$rgb]}_${device_name}" $width $height 31 $device $rgb 0 $display
        run_unit_test 6 "$caffe_classification_path" "${output_path}Brightness_${rgb_name[$rgb]}_${device_name}" $width $height 32 $device $rgb 0 $display
        run_unit_test 6 "$caffe_classification_path" "${output_path}Blend_${rgb_name[$rgb]}_${device_name}" $width $height 36 $device $rgb 0 $display

        # caffe detection
        run_unit_test 7 "$caffe_detection_path" "${output_path}WarpAffine_${rgb_name[$rgb]}_${device_name}" $width $height 37 $device $rgb 0 $display
        run_unit_test 7 "$caffe_detection_path" "${output_path}Blur_${rgb_name[$rgb]}_${device_name}" $width $height 7 $device $rgb 0 $display
        run_unit_test 7 "$caffe_detection_path" "${output_path}Rain_${rgb_name[$rgb]}_${device_name}" $width $height 42 $device $rgb 0 $display

        # caffe2 classification
        run_unit_test 8 "$caffe2_classification_path" "${output_path}CropCenter_${rgb_name[$rgb]}_${device_name}" $width $height 52 $device $rgb 0 $display
        # Re-enabled (was commented out in testAllScripts.sh under ROCM-33746/AICV-206).
        # Expected to be caught by the "ResizeCropMirror_*" skip-list entry: RPP's bilinear
        # sampler defect for resize_crop_mirror is still open (see test/common/skip_list.py
        # and test/README.md "Validation" for the real local re-run that confirmed this).
        run_unit_test 8 "$caffe2_classification_path" "${output_path}ResizeCropMirror_${rgb_name[$rgb]}_${device_name}" $width $height 53 $device $rgb 0 $display
        run_unit_test 8 "$caffe2_classification_path" "${output_path}Snow_${rgb_name[$rgb]}_${device_name}" $width $height 41 $device $rgb 0 $display

        # caffe2 detection
        run_unit_test 9 "$caffe2_detection_path" "${output_path}FishEye_${rgb_name[$rgb]}_${device_name}" $width $height 10 $device $rgb 0 $display
        run_unit_test 9 "$caffe2_detection_path" "${output_path}Pixelate_${rgb_name[$rgb]}_${device_name}" $width $height 19 $device $rgb 0 $display
        run_unit_test 9 "$caffe2_detection_path" "${output_path}CropCenterCMN_${rgb_name[$rgb]}_${device_name}" $width $height 55 $device $rgb 0 $display

        # COCO Keypoints
        run_unit_test 10 "$coco_keypoints_path" "${output_path}SNPNoise_${rgb_name[$rgb]}_${device_name}" 640 480 14 $device $rgb 0 $display
        run_unit_test 10 "$coco_keypoints_path" "${output_path}Rain_${rgb_name[$rgb]}_${device_name}" 640 480 15 $device $rgb 0 $display
        run_unit_test 10 "$coco_keypoints_path" "${output_path}Snow_${rgb_name[$rgb]}_${device_name}" 640 480 41 $device $rgb 0 $display

        # mxnet
        run_unit_test 11 "$mxnet_path" "${output_path}Jitter_${rgb_name[$rgb]}_${device_name}" $width $height 39 $device $rgb 0 $display
        run_unit_test 11 "$mxnet_path" "${output_path}Pixelate_${rgb_name[$rgb]}_${device_name}" $width $height 19 $device $rgb 0 $display
        run_unit_test 11 "$mxnet_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_mxnet" $width $height 25 $device $rgb 0 $display

        # Webdataset
        run_unit_test 12 "$webdataset_tar_path" "${output_path}Normalize_${rgb_name[$rgb]}_${device_name}" $width $height 57 $device $rgb 0 $display
        run_unit_test 12 "$webdataset_tar_path" "${output_path}Transpose_${rgb_name[$rgb]}_${device_name}" $width $height 58 $device $rgb 0 $display

        # CMN
        run_unit_test 0 "$image_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_FileReader" $width $height 25 $device $rgb 0 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_coco" $width $height 25 $device $rgb 0 $display
        run_unit_test 4 "$tf_classification_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_tfClassification" $width $height 25 $device $rgb 0 $display
        run_unit_test 5 "$tf_detection_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_tfDetection" $width $height 25 $device $rgb 0 $display
        run_unit_test 6 "$caffe_classification_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_caffeClassification" $width $height 25 $device $rgb 0 $display
        run_unit_test 7 "$caffe_detection_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_caffeDetection" $width $height 25 $device $rgb 0 $display
        run_unit_test 8 "$caffe2_classification_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_caffe2Classification" $width $height 25 $device $rgb 0 $display
        run_unit_test 9 "$caffe2_detection_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_caffe2Detection" $width $height 25 $device $rgb 0 $display
        run_unit_test 11 "$mxnet_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_mxnet" $width $height 25 $device $rgb 0 $display
        run_unit_test 12 "$webdataset_tar_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_webdataset" $width $height 25 $device $rgb 0 $display
        run_unit_test 13 "$numpy_data_path" "${output_path}CropMirrorNormalize_${rgb_name[$rgb]}_${device_name}_numpy" $width $height 25 $device $rgb 0 $display

        # crop
        run_unit_test 0 "$image_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_FileReader" $width $height 51 $device $rgb 0 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_coco" $width $height 51 $device $rgb 0 $display
        run_unit_test 4 "$tf_classification_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_tfClassification" $width $height 51 $device $rgb 0 $display
        run_unit_test 5 "$tf_detection_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_tfDetection" $width $height 51 $device $rgb 0 $display
        run_unit_test 6 "$caffe_classification_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_caffeClassification" $width $height 51 $device $rgb 0 $display
        run_unit_test 7 "$caffe_detection_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_caffeDetection" $width $height 51 $device $rgb 0 $display
        run_unit_test 8 "$caffe2_classification_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_caffe2Classification" $width $height 51 $device $rgb 0 $display
        run_unit_test 9 "$caffe2_detection_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_caffe2Detection" $width $height 51 $device $rgb 0 $display
        run_unit_test 11 "$mxnet_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_mxnet" $width $height 51 $device $rgb 0 $display
        run_unit_test 12 "$webdataset_tar_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_webdataset" $width $height 51 $device $rgb 0 $display
        run_unit_test 13 "$numpy_data_path" "${output_path}Crop_${rgb_name[$rgb]}_${device_name}_numpy" $width $height 51 $device $rgb 0 $display

        # resize
        # Last two parameters are interpolation type and scaling mode
        run_unit_test 0 "$image_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_bilinear_default_FileReader" $width $height 0 $device $rgb 0 $display 1 0
        run_unit_test 2 "$coco_detection_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_bilinear_stretch_coco" $width $height 0 $device $rgb 0 $display 1 1
        run_unit_test 4 "$tf_classification_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_bilinear_notsmaller_tfClassification" $width $height 0 $device $rgb 0 $display 1 2
        run_unit_test 5 "$tf_detection_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_bilinear_notlarger_tfDetection" $width $height 0 $device $rgb 0 $display 1 3
        run_unit_test 6 "$caffe_classification_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_bicubic_default_caffeClassification" $width $height 0 $device $rgb 0 $display 2 0
        run_unit_test 7 "$caffe_detection_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_nearestneighbor_default_caffeDetection" $width $height 0 $device $rgb 0 $display 0 0
        run_unit_test 8 "$caffe2_classification_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_lanczos_default_caffe2Classification" $width $height 0 $device $rgb 0 $display 3 0
        run_unit_test 9 "$caffe2_detection_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_triangular_default_caffe2Detection" $width $height 0 $device $rgb 0 $display 5 0
        run_unit_test 11 "$mxnet_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_gaussian_default_mxnet" $width $height 0 $device $rgb 0 $display 4 0
        run_unit_test 12 "$webdataset_tar_path" "${output_path}Resize_${rgb_name[$rgb]}_${device_name}_triangular_notsmaller_webdataset" $width $height 0 $device $rgb 0 $display 5 2

        # code coverage tests
        run_unit_test 14 "$image_path" "${output_path}BrightnessRandom_${rgb_name[$rgb]}_${device_name}" $width $height 3 $device $rgb 1 $display
        run_unit_test 15 "$coco_detection_path" "${output_path}FlipRandom_${rgb_name[$rgb]}_${device_name}" $width $height 6 $device $rgb 1 $display
        run_unit_test 15 "$coco_detection_path" "${output_path}RotateRandom_${rgb_name[$rgb]}_${device_name}" $width $height 2 $device $rgb 1 $display
        run_unit_test 16 "$coco_keypoints_path" "${output_path}ResizeMirrorNormalizeRandom_${rgb_name[$rgb]}_${device_name}" $width $height 56 $device $rgb 1 $display
        run_unit_test 17 "$caffe_classification_path" "${output_path}GammaRandom_${rgb_name[$rgb]}_${device_name}" $width $height 4 $device $rgb 1 $display
        run_unit_test 18 "$caffe2_classification_path" "${output_path}ContrastRandom_${rgb_name[$rgb]}_${device_name}" $width $height 5 $device $rgb 1 $display
        run_unit_test 19 "$mxnet_path" "${output_path}BlurRandom_${rgb_name[$rgb]}_${device_name}" $width $height 7 $device $rgb 1 $display
        run_unit_test 20 "$numpy_data_path" "${output_path}BlendRandom_${rgb_name[$rgb]}_${device_name}" $width $height 8 $device $rgb 1 $display
        run_unit_test 21 "$image_path" "${output_path}WarpAffineRandom_${rgb_name[$rgb]}_${device_name}" $width $height 9 $device $rgb 1 $display
        run_unit_test 22 "$caffe_classification_path" "${output_path}SNPNoise_${rgb_name[$rgb]}_${device_name}" $width $height 13 $device $rgb 1 $display
        run_unit_test 23 "$caffe2_classification_path" "${output_path}Snow_${rgb_name[$rgb]}_${device_name}" $width $height 14 $device $rgb 1 $display
        # one_hot_labels=1000 (not 1): this dataset's real labels go up to at least 9 (see
        # test/TESTING.md "Validation evidence" -- empirically confirmed; 1000 matches the
        # convention tests/python_api/tf_classification_reader.py already uses for this
        # same data). The legacy testAllScripts.sh passes 1 here, which crashes
        # (rocalGetOneHotImageLabels throws) the moment a real label >= 1 appears; that
        # script just never checked the exit code.
        run_unit_test 24 "$tf_classification_path" "${output_path}Rain_${rgb_name[$rgb]}_${device_name}" $width $height 15 $device $rgb 1000 $display
        run_unit_test 25 "$webdataset_tar_path" "${output_path}FogRandom_${rgb_name[$rgb]}_${device_name}" $width $height 17 $device $rgb 1 $display
        run_unit_test 26 "$coco_detection_path" "${output_path}CropResizeRandom_${rgb_name[$rgb]}_${device_name}" $width $height 1 $device $rgb 1 $display
        run_unit_test 27 "$tf_raw_classification_path" "${output_path}Snow_${rgb_name[$rgb]}_${device_name}_tfraw" $width $height 41 $device $rgb 0 $display
        run_unit_test 28 "$tf_raw_classification_path" "${output_path}SNPNoise_${rgb_name[$rgb]}_${device_name}_tfraw" $width $height 40 $device $rgb 0 $display
        run_unit_test 0 "$image_path" "${output_path}RandomResizedCrop_${rgb_name[$rgb]}_${device_name}" $width $height 63 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}ExposureRandom_${rgb_name[$rgb]}_${device_name}" $width $height 20 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}HueRandom_${rgb_name[$rgb]}_${device_name}" $width $height 21 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}SaturationRandom_${rgb_name[$rgb]}_${device_name}" $width $height 22 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}ColorTwistRandom_${rgb_name[$rgb]}_${device_name}" $width $height 24 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}VignetteRandom_${rgb_name[$rgb]}_${device_name}" $width $height 11 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}JitterRandom_${rgb_name[$rgb]}_${device_name}" $width $height 12 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}ColorTempRandom_${rgb_name[$rgb]}_${device_name}" $width $height 16 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}CropRandom_${rgb_name[$rgb]}_${device_name}" $width $height 26 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}ResizeCropMirrorRandom_${rgb_name[$rgb]}_${device_name}" $width $height 27 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}CropResize_${rgb_name[$rgb]}_${device_name}" $width $height 30 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}SSDRandomCrop_${rgb_name[$rgb]}_${device_name}" $width $height 54 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}RandomCrop_${rgb_name[$rgb]}_${device_name}" $width $height 59 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}ROIResize_${rgb_name[$rgb]}_${device_name}" $width $height 60 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Nop_${rgb_name[$rgb]}_${device_name}" $width $height 61 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}ResizeMirrorNormalize_${rgb_name[$rgb]}_${device_name}" $width $height 56 $device $rgb 1 $display

        run_unit_test 2 "$coco_detection_path" "${output_path}ColorCastRandom_${rgb_name[$rgb]}_${device_name}" $width $height 64 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}ColorCast_${rgb_name[$rgb]}_${device_name}" $width $height 65 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}GridMask_${rgb_name[$rgb]}_${device_name}" $width $height 66 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}NonLinearBlendRandom_${rgb_name[$rgb]}_${device_name}" $width $height 67 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}NonLinearBlend_${rgb_name[$rgb]}_${device_name}" $width $height 68 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}MedianFilter_${rgb_name[$rgb]}_${device_name}" $width $height 69 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}GaussianFilterRandom_${rgb_name[$rgb]}_${device_name}" $width $height 70 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}GaussianFilter_${rgb_name[$rgb]}_${device_name}" $width $height 71 $device $rgb 1 $display

        run_unit_test 2 "$coco_detection_path" "${output_path}Dilate_${rgb_name[$rgb]}_${device_name}" $width $height 72 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Erode_${rgb_name[$rgb]}_${device_name}" $width $height 73 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Magnitude_${rgb_name[$rgb]}_${device_name}" $width $height 74 $device $rgb 1 $display
        # Re-enabled (was commented out in testAllScripts.sh under ROCM-33746). Phase and the
        # BitwiseAnd/Or/Xor cases below build their second operand with rocalRotateFixed(...,
        # 45, ...) (default BILINEAR interpolation), an open RPP defect that is unrelated to
        # these kernels themselves. Empirically re-confirmed locally on gfx1201: HOST fails for
        # real, HIP passes cleanly -- see the "Phase_*_host"/"BitwiseAnd_*_host"/
        # "BitwiseOr_*_host"/"BitwiseXor_*_host" entries in test/common/skip_list.py and
        # test/README.md "Validation" for the exact numbers. Only the HOST verdict is skipped;
        # HIP is verified for real.
        run_unit_test 2 "$coco_detection_path" "${output_path}Phase_${rgb_name[$rgb]}_${device_name}" $width $height 75 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Threshold_${rgb_name[$rgb]}_${device_name}" $width $height 76 $device $rgb 1 $display
        # Re-enabled on both backends (testAllScripts.sh only ever ran this on HIP, citing a known
        # RPP bug that blackens in-bounds output on HOST). The real, empirical re-run on gfx1201
        # shows the OPPOSITE of that legacy assumption: HOST passes cleanly and HIP fails
        # reproducibly. The "WarpPerspective_*_hip" skip-list entry suppresses only the HIP
        # verdict; HOST is verified for real. See test/common/skip_list.py and test/README.md
        # "Validation" -- this discrepancy with the legacy comment is flagged there for a human
        # to reconcile, not silently resolved either way.
        run_unit_test 2 "$coco_detection_path" "${output_path}WarpPerspective_${rgb_name[$rgb]}_${device_name}" $width $height 77 $device $rgb 1 $display

        # Re-enabled (was commented out in testAllScripts.sh, "Disable until RPP fix is merged",
        # no ticket cited). Empirically re-confirmed locally on gfx1201: this op passes cleanly
        # on BOTH backends today. Not skip-listed -- verified for real on both backends.
        run_unit_test 2 "$coco_detection_path" "${output_path}Remap_${rgb_name[$rgb]}_${device_name}" $width $height 78 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}CropAndPatch_${rgb_name[$rgb]}_${device_name}" $width $height 79 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Ricap_${rgb_name[$rgb]}_${device_name}" $width $height 80 $device $rgb 1 $display
        # Re-enabled alongside Phase above, same rotate-composition root cause (ROCM-33746);
        # HOST fails for real, HIP passes cleanly -- see skip_list.py.
        run_unit_test 2 "$coco_detection_path" "${output_path}BitwiseAnd_${rgb_name[$rgb]}_${device_name}" $width $height 81 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}BitwiseOr_${rgb_name[$rgb]}_${device_name}" $width $height 82 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}BitwiseXor_${rgb_name[$rgb]}_${device_name}" $width $height 83 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}BitwiseNot_${rgb_name[$rgb]}_${device_name}" $width $height 84 $device $rgb 1 $display
        run_unit_test 2 "$coco_detection_path" "${output_path}Erase_${rgb_name[$rgb]}_${device_name}" $width $height 85 $device $rgb 1 $display

        run_unit_test 2 "$coco_detection_path" "${output_path}GaussianNoiseRandom_${rgb_name[$rgb]}_${device_name}" $width $height 86 $device $rgb 1 $display
        # one_hot_labels=1000, not 1 -- same fix and rationale as the Rain invocation above.
        run_unit_test 4 "$tf_classification_path" "${output_path}ShotNoiseRandom_${rgb_name[$rgb]}_${device_name}" $width $height 88 $device $rgb 1000 $display
        run_unit_test 0 "$image_path" "${output_path}SpatterRandom_${rgb_name[$rgb]}_${device_name}" $width $height 90 $device $rgb 0 $display
        run_unit_test 8 "$caffe2_classification_path" "${output_path}Log_${rgb_name[$rgb]}_${device_name}" $width $height 92 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}ColorJitterRandom_${rgb_name[$rgb]}_${device_name}" $width $height 93 $device $rgb 0 $display
        run_unit_test 0 "$image_path" "${output_path}WaterRandom_${rgb_name[$rgb]}_${device_name}" $width $height 95 $device $rgb 1 $display

        run_unit_test 2 "$coco_detection_path" "${output_path}GaussianNoise_${rgb_name[$rgb]}_${device_name}" $width $height 87 $device $rgb 0 $display
        run_unit_test 4 "$tf_classification_path" "${output_path}ShotNoise_${rgb_name[$rgb]}_${device_name}" $width $height 89 $device $rgb 0 $display
        run_unit_test 0 "$image_path" "${output_path}Spatter_${rgb_name[$rgb]}_${device_name}" $width $height 91 $device $rgb 0 $display
        run_unit_test 0 "$image_path" "${output_path}ColorJitter_${rgb_name[$rgb]}_${device_name}" $width $height 94 $device $rgb 0 $display
        run_unit_test 0 "$image_path" "${output_path}Water_${rgb_name[$rgb]}_${device_name}" $width $height 96 $device $rgb 0 $display

        run_unit_test 0 "$image_path" "${output_path}ChannelPermute_${rgb_name[$rgb]}_${device_name}" $width $height 97 $device $rgb 1 $display
        run_unit_test 6 "$caffe_classification_path" "${output_path}JpegCompressionDistortionRandom_${rgb_name[$rgb]}_${device_name}" $width $height 98 $device $rgb 1 $display
        run_unit_test 11 "$mxnet_path" "${output_path}LUT_${rgb_name[$rgb]}_${device_name}" $width $height 100 $device $rgb 1 $display
        run_unit_test 14 "$image_path" "${output_path}PosterizeRandom_${rgb_name[$rgb]}_${device_name}" $width $height 101 $device $rgb 1 $display
        run_unit_test 15 "$coco_detection_path" "${output_path}SolarizeRandom_${rgb_name[$rgb]}_${device_name}" $width $height 103 $device $rgb 1 $display
        run_unit_test 0 "$image_path" "${output_path}ColorToGreyscale_${rgb_name[$rgb]}_${device_name}" $width $height 105 $device $rgb 0 $display

        run_unit_test 6 "$caffe_classification_path" "${output_path}JpegCompressionDistortion_${rgb_name[$rgb]}_${device_name}" $width $height 99 $device $rgb 0 $display
        run_unit_test 8 "$caffe2_classification_path" "${output_path}Posterize_${rgb_name[$rgb]}_${device_name}" $width $height 102 $device $rgb 0 $display
        run_unit_test 11 "$mxnet_path" "${output_path}Solarize_${rgb_name[$rgb]}_${device_name}" $width $height 104 $device $rgb 0 $display

        run_unit_test 0 "$image_path" "${output_path}TensorReduction_${rgb_name[$rgb]}_${device_name}" $width $height 106 $device $rgb 0 $display

        # to_tensor coverage tests
        for ((memcpy_backend=0;memcpy_backend<=1;memcpy_backend++))
        do
            for ((output_layout=0;output_layout<=1;output_layout++))
            do
                for ((reverse_channels=0;reverse_channels<=1;reverse_channels++))
                do
                    run_unit_test 0 "$image_path" "${output_path}Copy_${rgb_name[$rgb]}_${device_name}" $width $height 23 $device $rgb 1 $display 1 0 $memcpy_backend $output_layout $reverse_channels
                done
            done
        done
    done
done

pwd

# Run the new, de-duplicated comparator (test/common/image_comparison.py) instead of the
# legacy tests/cpp_api/unit_tests/pixel_comparison/image_comparison.py.
python3 "$comparator" "$golden_output_path" "$output_path"
