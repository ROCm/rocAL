# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

"""Checks that reset() after a partly consumed epoch leaves the next epochs intact.

The loaders prefetch ahead of the caller. A reset drops the batches that were prefetched but never
returned, so the read pointer has to be moved over them. Otherwise every later epoch starts part way
through the dataset, skips the images the prefetched batches held and repeats the last image to keep
the row count unchanged, with no error. See ROCM-34956 and https://github.com/ROCm/rocAL/issues/645.

For each last batch policy the check reads full epochs from one pipeline as a control, then abandons
epoch 0 of a fresh pipeline after every possible number of batches, calls reset() once or twice, and
requires the epochs that follow to return exactly the images the control returned.

Usage: python3 reset_partial_epoch_test.py [cpu|gpu] [image_folder]
"""

import os
import sys

import numpy as np

import amd.rocal.fn as fn
import amd.rocal.types as types
from amd.rocal.pipeline import pipeline_def
from amd.rocal.plugin.generic import ROCALGenericIterator

SEED = 1549361629
BATCH_SIZE = 48  # Does not divide the 256 image data set, so the last batch is a partial one
EPOCHS_AFTER_RESET = 2

DEFAULT_IMAGE_DIR = os.environ.get("ROCM_PATH", "/opt/rocm") + "/share/rocal/test/data/images/AMD-tinyDataSet"

# (name, last_batch_policy, pad_last_batch). Padded and unpadded readers and a dropping policy
# advance the read pointer differently at the end of an epoch.
POLICIES = [
    ("partial_pad", types.LAST_BATCH_PARTIAL, True),
    ("fill_nopad", types.LAST_BATCH_FILL, False),
    ("drop_pad", types.LAST_BATCH_DROP, True),
]


@pipeline_def(seed=SEED)
def image_pipeline(path, device, policy, pad):
    jpegs, _ = fn.readers.file(file_root=path)
    images = fn.decoders.image(
        jpegs,
        file_root=path,
        device=device,
        output_type=types.RGB,
        shard_id=0,
        num_shards=1,
        random_shuffle=False,
        last_batch_policy=policy,
        pad_last_batch=pad,
    )
    return fn.brightness_fixed(images)


def build(path, device, policy, pad):
    pipe = image_pipeline(
        batch_size=BATCH_SIZE,
        num_threads=1,
        device_id=0,
        rocal_cpu=(device == "cpu"),
        tensor_layout=types.NHWC,
        reverse_channels=True,
        mean=[0, 0, 0],
        std=[255, 255, 255],
        device=device,
        path=path,
        policy=policy,
        pad=pad,
    )
    pipe.build()
    return pipe, ROCALGenericIterator(pipe)


def batch_names(pipe):
    lengths = np.zeros(BATCH_SIZE, dtype=np.int32)
    total = pipe.get_image_name_length(lengths)
    raw = pipe.get_image_name(max(int(total), 1))
    raw = raw if isinstance(raw, (bytes, bytearray)) else str(raw).encode()
    names, offset = [], 0
    for length in lengths.tolist():
        names.append(raw[offset:offset + length].decode("utf-8", errors="replace"))
        offset += length
    return names


def read_epoch(pipe, iterator, stop=None):
    """Returns the image names of one epoch, left after `stop` batches when it is given."""
    names, batches = [], 0
    for _ in iterator:
        names += batch_names(pipe)
        batches += 1
        if stop is not None and batches == stop:
            break
    return names, batches


def summarize(names, reference):
    if names == reference:
        return "same as the control"
    missing = sorted(set(reference) - set(names))
    return (f"starts at {names[0]}, expected {reference[0]}; {len(missing)} images missing"
            f"{' (' + missing[0] + ' .. ' + missing[-1] + ')' if missing else ''}")


def main():
    device = "cpu"
    path = DEFAULT_IMAGE_DIR
    if len(sys.argv) > 1 and sys.argv[1].lower() == "gpu":
        device = "gpu"
    if len(sys.argv) > 2:
        path = sys.argv[2]

    failures = 0
    for name, policy, pad in POLICIES:
        pipe, iterator = build(path, device, policy, pad)
        control = []
        for _ in range(1 + EPOCHS_AFTER_RESET):
            control.append(read_epoch(pipe, iterator)[0])
            iterator.reset()
        batches_per_epoch = -(-len(control[0]) // BATCH_SIZE)
        del iterator

        for stop in range(1, batches_per_epoch):
            for resets in (1, 2):
                pipe, iterator = build(path, device, policy, pad)
                read_epoch(pipe, iterator, stop)
                for _ in range(resets):
                    iterator.reset()
                for epoch in range(1, 1 + EPOCHS_AFTER_RESET):
                    names, _ = read_epoch(pipe, iterator)
                    iterator.reset()
                    ok = names == control[epoch]
                    failures += not ok
                    print(f"{'PASS' if ok else 'FAIL'}  {name:12s} stopped after {stop} of {batches_per_epoch} batches, "
                          f"{resets} reset(s), epoch {epoch}: {summarize(names, control[epoch])}")
                del iterator

    if failures:
        print(f"\n{failures} epoch(s) differ from the control: reset() after a partly consumed epoch left the "
              "read pointer part way through the dataset")
        sys.exit(1)
    print("\nAll epochs after a reset of a partly consumed epoch match the control")


if __name__ == "__main__":
    main()
