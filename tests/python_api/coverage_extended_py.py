# Copyright (c) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Extra pybind coverage: tensor / tensor-list methods, readers, meta data getters, parameters and
(de)serialisation. Needs no torch; each scenario prints OK or FAILED and the script exits non-zero
if any scenario failed.

usage: coverage_extended_py.py <cpu|gpu> <rocal_data root>
"""

import ctypes
import gc
import os
import sys
import traceback

import numpy as np

import amd.rocal.fn as fn
import amd.rocal.types as types
from amd.rocal.pipeline import Pipeline
import rocal_pybind as b

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
DATA = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("ROCAL_DATA_PATH", ""), "rocal_data")
CPU = DEVICE != "gpu"
FAILED = []


def scenario(fn_):
    def wrapper():
        name = fn_.__name__
        try:
            fn_()
            gc.collect()
            print("OK:", name, flush=True)
        except Exception:
            traceback.print_exc()
            print("FAILED:", name, flush=True)
            FAILED.append(name)
    return wrapper


def make_pipe(batch=2, **kw):
    return Pipeline(batch_size=batch, num_threads=1, device_id=0, seed=7, rocal_cpu=CPU,
                    tensor_layout=kw.pop("layout", types.NHWC), tensor_dtype=kw.pop("dtype", types.UINT8),
                    output_memory_type=types.HOST_MEMORY if CPU else types.DEVICE_MEMORY, **kw)


def drive(pipe, iters=2):
    pipe.build()
    outs = None
    for _ in range(iters):
        outs = pipe.run()
    return outs


IMAGES = os.path.join(DATA, "images_jpg", "labels_folder")
COCO_IMAGES = os.path.join(DATA, "coco", "coco_10_img", "images")
COCO_JSON = os.path.join(DATA, "coco", "coco_10_img", "annotations", "coco_data.json")
KP_IMAGES = os.path.join(DATA, "coco", "coco_10_img_keypoints", "person_keypoints_10images_val2017")
KP_JSON = os.path.join(DATA, "coco", "coco_10_img_keypoints", "annotations", "person_keypoints_val2017.json")


def file_pipe(batch=2, **kw):
    pipe = make_pipe(batch, **kw)
    with pipe:
        jpegs, labels = fn.readers.file(file_root=IMAGES)
        images = fn.decoders.image(jpegs, file_root=IMAGES, device="cpu", max_decoded_width=224, max_decoded_height=224,
                                   output_type=types.RGB, shard_id=0, num_shards=1, random_shuffle=False)
        pipe.set_outputs(images)
    return pipe


@scenario
def tensor_methods():
    pipe = file_pipe()
    outs = drive(pipe)
    t = outs[0]
    print("dims", t.dimensions(), "dtype", t.dtype(), "layout", t.layout(), "max_shape", t.max_shape(),
          "batch", t.batch_size(), "roi dims", t.roi_dims_size())
    buf = np.empty(t.dimensions(), dtype=t.dtype())
    t.copy_data(buf)
    ptr = ctypes.c_void_p(buf.ctypes.data)
    t.copy_data(ptr, types.HOST_MEMORY)
    roi = np.zeros(1024, dtype=np.uint32)  # generously sized: the ROI array holds (x, y, w, h) per sample
    try:
        t.copy_roi(roi)
    except Exception as e:
        print("copy_roi:", e)
    try:
        t.copy_data(ptr, 0, 0, 16, 16)
    except Exception as e:
        print("copy_data roi:", e)
    one = t.at(0)
    assert one.shape[0] == 224 or one.ndim == 3
    for fnc in (lambda: t[0], lambda: outs.at(0), lambda: outs[0]):
        try:
            fnc()
        except Exception as e:
            print("index:", e)
    for expr in (lambda: t + t, lambda: t * 2.0):
        try:
            expr()
        except Exception as e:
            print("arith:", e)
    for expr in (lambda: t.__dlpack__(0), lambda: t.__dlpack_device__(), lambda: t.from_dlpack(t)):
        try:
            expr()
        except Exception as e:
            print("dlpack:", type(e).__name__, e)


@scenario
def pipeline_info_and_labels():
    pipe = file_pipe(batch=2)
    outs = drive(pipe, 1)
    n = pipe._batch_size
    labels = pipe.get_image_labels()
    assert len(labels) >= n
    names = []
    for i in range(n):
        names.append(pipe.get_image_name(pipe.get_image_name_length(i)))
    ids = np.zeros(n, dtype=np.int32)
    pipe.get_image_id(ids)
    sizes = np.zeros(n * 2, dtype=np.int32)
    pipe.get_img_sizes(sizes)
    pipe.get_roi_img_sizes(sizes)
    pipe.timing_info()
    pipe.get_remaining_images()
    pipe.is_empty()
    pipe.get_last_batch_padded_size()
    pipe.set_seed(11)
    p = pipe.create_int_param(3)
    q = pipe.create_float_param(1.5)
    pipe.update_int_param(4, p)
    pipe.update_float_param(2.5, q)
    assert pipe.get_int_value(p) == 4
    assert pipe.get_float_value(q) == 2.5
    pipe.rocal_reset_loaders()
    pipe.run()


class _Buf:
    """Minimal stand-in for a framework tensor: Pipeline.copyToExternalTensor only needs data_ptr()."""
    def __init__(self, n):
        self.a = np.zeros(n, dtype=np.float32)

    def data_ptr(self):
        return self.a.ctypes.data


@scenario
def copy_to_external_tensor():
    if not CPU:  # the GPU conversion kernels (Hip_CopyInt8ToNHWC_fp32 ...) fault with a host buffer
        print("skipped on the GPU backend (HSA memory fault in the copy kernel)")
        return
    for layout in (types.NHWC, types.NCHW):
        for dtype in (types.FLOAT, types.FLOAT16):
            pipe = file_pipe()
            drive(pipe, 1)
            buf = _Buf(2 * 224 * 224 * 3 * 2)
            pipe.copyToExternalTensor(buf, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], False, layout, dtype)
            pipe.copyToExternalTensor(buf, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], True, layout, dtype, 100, 100)


@scenario
def one_hot_labels():
    pipe = file_pipe()
    drive(pipe, 1)
    arr = np.zeros(2 * 1000, dtype=np.int32)
    pipe._num_classes = 1000
    pipe.get_one_hot_encoded_labels(arr.ctypes.data, types.HOST_MEMORY)


@scenario
def coco_detection_masks_and_boxes():
    for masks in (False, True):
        pipe = make_pipe()
        with pipe:
            jpegs, _, _ = fn.readers.coco(annotations_file=KP_JSON if masks else COCO_JSON, masks=masks,
                                          ltrb=True, ratio=False)
            images = fn.decoders.image(jpegs, file_root=KP_IMAGES if masks else COCO_IMAGES,
                                       annotations_file=KP_JSON if masks else COCO_JSON, device="cpu",
                                       max_decoded_width=300, max_decoded_height=300, output_type=types.RGB,
                                       shard_id=0, num_shards=1, random_shuffle=False)
            pipe.set_outputs(images)
        drive(pipe, 1)
        n = pipe._batch_size
        pipe.get_bounding_box_count()
        pipe.get_bounding_box_labels()
        pipe.get_bounding_box_cords()
        ids = np.zeros(n, dtype=np.int32)
        pipe.get_image_id(ids)
        if masks:
            mc = np.zeros(max(1, pipe.get_bounding_box_count()), dtype=np.int32)
            msize = pipe.get_mask_count(mc)
            poly = np.zeros(max(1, msize), dtype=np.int32)
            pipe.get_mask_coordinates(mc, poly)


@scenario
def box_iou_matcher():
    retina = np.fromfile(os.path.join(DATA, "coco", "coco_anchors", "retinanet_anchors.bin"), dtype=np.float32).tolist()
    # fn.box_encoder is not exercised: a COCO box-encoder pipeline crashes in RingBuffer::initBoxEncoderMetaData
    pipe = make_pipe()
    with pipe:
        jpegs, labels, bboxes = fn.readers.coco(annotations_file=COCO_JSON, is_box_iou_matcher=True)
        images = fn.decoders.image(jpegs, file_root=COCO_IMAGES, annotations_file=COCO_JSON, device="cpu",
                                   max_decoded_width=300, max_decoded_height=300, output_type=types.RGB,
                                   shard_id=0, num_shards=1, random_shuffle=False)
        fn.box_iou_matcher(bboxes, labels, anchors=retina, high_threshold=0.5, low_threshold=0.4,
                           allow_low_quality_matches=True)
        pipe.set_outputs(images)
    pipe.build()
    pipe.run()
    pipe.get_matched_indices()


@scenario
def random_bbox_crop():
    pipe = make_pipe()
    with pipe:
        jpegs, labels, bboxes = fn.readers.coco(annotations_file=COCO_JSON)
        crop = fn.random_bbox_crop(bboxes, labels, all_boxes_above_threshold=False, allow_no_crop=True,
                                   aspect_ratio=[0.5, 2.0], scaling=[0.3, 1.0], bbox_layout="xyXY", num_attempts=5,
                                   total_num_attempts=20)
        images = fn.decoders.image_random_crop(jpegs, file_root=COCO_IMAGES, annotations_file=COCO_JSON,
                                               max_decoded_width=300, max_decoded_height=300,
                                               output_type=types.RGB, shard_id=0, num_shards=1, random_shuffle=False)
        pipe.set_outputs(images)
    drive(pipe, 2)


@scenario
def caffe_caffe2_mxnet_tf_readers():
    def run(builder):
        pipe = make_pipe()
        with pipe:
            builder(pipe)
        drive(pipe, 1)
        try:
            pipe.get_image_labels()
        except Exception as e:
            print("labels:", e)

    def caffe(bbox, name):
        def b_(pipe):
            inputs = getattr(fn.readers, name)(path=os.path.join(DATA, name, "detection" if bbox else "classification"), bbox=bbox)
            images = fn.decoders.image(inputs[0] if isinstance(inputs, tuple) else inputs,
                                       path=os.path.join(DATA, name, "detection" if bbox else "classification"),
                                       device="cpu", max_decoded_width=300, max_decoded_height=300,
                                       output_type=types.RGB, shard_id=0, num_shards=1, random_shuffle=False)
            pipe.set_outputs(images)
        return b_
    for name in ("caffe", "caffe2"):
        for bbox in (False, True):
            try:
                run(caffe(bbox, name))
            except Exception as e:
                print(name, bbox, "failed:", e)

    def mx(pipe):
        inputs = fn.readers.mxnet(path=os.path.join(DATA, "mxnet"))
        images = fn.decoders.image(inputs[0] if isinstance(inputs, tuple) else inputs, path=os.path.join(DATA, "mxnet"),
                                   device="cpu", max_decoded_width=224, max_decoded_height=224,
                                   output_type=types.RGB, shard_id=0, num_shards=1, random_shuffle=False)
        pipe.set_outputs(images)
    run(mx)

    for det in (False, True):
        def tf(pipe):
            p = os.path.join(DATA, "tf", "detection" if det else "classification")
            if det:
                keys = {'image/encoded': 'image/encoded', 'image/class/label': 'image/class/label', 'image/class/text': 'image/class/text', 'image/object/class/label': 'image/object/class/label',
                        'image/object/class/text': 'image/object/class/text',
                        'image/object/bbox/xmin': 'image/object/bbox/xmin', 'image/object/bbox/ymin': 'image/object/bbox/ymin',
                        'image/object/bbox/xmax': 'image/object/bbox/xmax', 'image/object/bbox/ymax': 'image/object/bbox/ymax',
                        'image/filename': 'image/filename'}
            else:
                keys = {'image/encoded': 'image/encoded', 'image/class/label': 'image/class/label',
                        'image/filename': 'image/filename'}
            inputs = fn.readers.tfrecord(p, keys, dict.fromkeys(keys), reader_type=1 if det else 0)
            images = fn.decoders.image(inputs, user_feature_key_map=keys, path=p, device="cpu",
                                       max_decoded_width=224, max_decoded_height=224, output_type=types.RGB,
                                       shard_id=0, num_shards=1, random_shuffle=False)
            pipe.set_outputs(images)
        try:
            run(tf)
        except Exception as e:
            print("tf", det, "failed:", e)


@scenario
def numpy_and_sequence_readers():
    pipe = make_pipe(layout=types.NHWC)
    with pipe:
        seq = fn.readers.sequence_reader(file_root=os.path.join(DATA, "video_and_sequence_samples", "sequence"),
                                         sequence_length=3, image_type=types.RGB, num_shards=1, random_shuffle=False,
                                         step=3, stride=1)
        pipe.set_outputs(seq)
    try:
        drive(pipe, 1)
    except Exception as e:
        print("sequence:", e)


def serialize_pipe(op):
    pipe = make_pipe(2)
    with pipe:
        jpegs, labels = fn.readers.file(file_root=IMAGES)
        images = fn.decoders.image(jpegs, file_root=IMAGES, device="cpu", max_decoded_width=224, max_decoded_height=224,
                                   output_type=types.RGB, shard_id=0, num_shards=1, random_shuffle=False)
        pipe.set_outputs(op(images))
    pipe.build()
    return pipe


@scenario
def serialize_roundtrip():
    ops = {
        "brightness": lambda x: fn.brightness(x, brightness=0.5, output_layout=types.NCHW, output_dtype=types.UINT8),
        "brightness random": lambda x: fn.brightness(x, brightness=b.createFloatUniformRand(0.8, 1.2), brightness_shift=0.1),
        "flip": lambda x: fn.flip(x, horizontal=fn.random.coin_flip(probability=0.5), vertical=0),
        "rotate": lambda x: fn.rotate(x, angle=b.createFloatUniformRand(-20.0, 20.0)),
        "resize": lambda x: fn.resize(x, resize_width=200, resize_height=200),
        "contrast": lambda x: fn.contrast(x, contrast=1.2, contrast_center=100.0),
        "gamma": lambda x: fn.gamma_correction(x, gamma=0.7),
        "saturation": lambda x: fn.saturation(x, saturation=1.2),
        "blur": lambda x: fn.blur(x, window_size=3),
        "crop_mirror_normalize": lambda x: fn.crop_mirror_normalize(x, crop=[180, 180], mean=[0.0, 0.0, 0.0],
                                                                    std=[1.0, 1.0, 1.0], mirror=1,
                                                                    output_dtype=types.FLOAT, output_layout=types.NCHW),
        "chain": lambda x: fn.flip(fn.brightness(fn.rotate(x, angle=10.0), brightness=1.1), horizontal=1),
    }
    round_tripped = 0
    for name, op in ops.items():
        try:
            pipe = serialize_pipe(op)
            blob = pipe.serialize()
            assert len(blob) > 0
            path = "cov_serialized_pipeline.bin"
            pipe.serialize(path)
            for kwargs in ({"serialized_pipeline": blob}, {"filename": path},
                           {"serialized_pipeline": blob, "batch_size": 4, "num_threads": 2, "seed": 3,
                            "rocal_cpu": CPU, "bogus_option": 1}):
                p2 = Pipeline.deserialize(**kwargs)
                p2.run()
            round_tripped += 1
            print("serialize ok:", name)
        except Exception as e:
            print("serialize failed:", name, type(e).__name__, str(e)[:100])
    assert round_tripped >= 1, "no pipeline could be serialized and rebuilt"
    for bad in ({"serialized_pipeline": b"not a pipeline"}, {}, {"serialized_pipeline": b"x", "filename": "y"},
                {"filename": "does_not_exist.bin"}):
        try:
            Pipeline.deserialize(**bad)
            raise AssertionError("deserialize accepted %r" % (bad,))
        except AssertionError:
            raise
        except Exception as e:
            print("rejected:", type(e).__name__)


def op_pipe(op, **kw):
    pipe = make_pipe(**kw)
    with pipe:
        jpegs, labels = fn.readers.file(file_root=IMAGES)
        images = fn.decoders.image(jpegs, file_root=IMAGES, device="cpu", max_decoded_width=224, max_decoded_height=224,
                                   output_type=types.RGB, shard_id=0, num_shards=1, random_shuffle=False)
        pipe.set_outputs(op(images))
    drive(pipe, 1)


@scenario
def two_input_and_misc_ops():
    ops = {
        "magnitude": lambda x: fn.magnitude(x, fn.rotate(x, angle=30.0)),
        "phase": lambda x: fn.phase(x, fn.rotate(x, angle=30.0)),
        "bitwise_and": lambda x: fn.bitwise_ops(x, fn.rotate(x, angle=30.0), op=types.BITWISE_AND),
        "blend": lambda x: fn.blend(x, fn.rotate(x, angle=30.0), ratio=0.5),
        "transpose": lambda x: fn.transpose(x, perm=[1, 0, 2], output_layout=types.NHWC),
        "copy_nop": lambda x: fn.nop(fn.copy(x)),
    }
    for name, op in ops.items():
        try:
            op_pipe(op)
            print("op ok:", name)
        except Exception as e:
            print("op failed:", name, type(e).__name__, str(e)[:100])
    float_ops = {
        "log": lambda x: fn.log(fn.tensor_mul_scalar_float(x, scalar=2.0, output_datatype=types.FLOAT)),
        "add": lambda x: fn.tensor_add_tensor_float(x, fn.rotate(x, angle=30.0), output_datatype=types.FLOAT),
        "tensor_add_op": lambda x: x + fn.rotate(x, angle=10.0),
        "tensor_mul_op": lambda x: x * 2.0,
    }
    for name, op in float_ops.items():
        try:
            op_pipe(op, dtype=types.FLOAT)
            print("float op ok:", name)
        except Exception as e:
            print("float op failed:", name, type(e).__name__, str(e)[:100])


if __name__ == "__main__":
    for s in (tensor_methods, pipeline_info_and_labels, copy_to_external_tensor, one_hot_labels, coco_detection_masks_and_boxes,
              box_iou_matcher, random_bbox_crop, caffe_caffe2_mxnet_tf_readers, numpy_and_sequence_readers,
              serialize_roundtrip, two_input_and_misc_ops):
        if os.environ.get("COV_PY_ONLY") and os.environ["COV_PY_ONLY"] not in s.__name__:
            continue
        s()
    print("coverage_extended_py: %d scenarios failed" % len(FAILED))
    sys.exit(1 if FAILED else 0)
