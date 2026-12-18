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

A second check covers a restored pipeline. It saves a checkpoint part way through epoch 0, restores it
into a fresh pipeline, and requires the rest of epoch 0 and the epochs after a reset to return the same
images the original pipeline returned. The checkpoint holds the file index and the number of samples
read in the epoch, and both the end of the epoch and the skip at reset depend on them.

Phase 0 and Phase 1 of the rocAL test suite revamp are implemented (test-script correctness and the
C++ GoogleTest operation suite). This check belongs in a later phase as per the plan: the iterator
level check in the Phase 2 pytest harness (framework iterator tests) and the epoch and checkpoint
checks in the Phase 5 reader/loader conformance matrix. Until that lands, this script is the
regression test for #645.

Usage: python3 reset_partial_epoch_test.py [cpu|gpu] [image_folder]
"""

import os
import sys
import time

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


CHECKPOINT_AFTER_BATCHES = 2  # Batches read before the checkpoint is taken in the restore check


@pipeline_def(seed=SEED)
def image_pipeline(path, device, policy, pad, shuffle, shard_id, num_shards):
    jpegs, _ = fn.readers.file(file_root=path)
    images = fn.decoders.image(
        jpegs,
        file_root=path,
        device=device,
        output_type=types.RGB,
        shard_id=shard_id,
        num_shards=num_shards,
        random_shuffle=shuffle,
        last_batch_policy=policy,
        pad_last_batch=pad,
    )
    return fn.brightness_fixed(images)


def build(path, device, policy, pad, shuffle=False, checkpointing=False, shard_id=0, num_shards=1):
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
        shuffle=shuffle,
        shard_id=shard_id,
        num_shards=num_shards,
        enable_checkpointing=checkpointing,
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
    if not names:
        return f"no images returned, expected {len(reference)}"
    missing = sorted(set(reference) - set(names))
    return (f"starts at {names[0]}, expected {reference[0]}; {len(missing)} images missing"
            f"{' (' + missing[0] + ' .. ' + missing[-1] + ')' if missing else ''}")


def check_restore(path, device, name, policy, pad, shuffle=False, batches=CHECKPOINT_AFTER_BATCHES, shard_id=0, num_shards=1):
    """Restores a checkpoint taken `batches` batches into epoch 0 and compares it with the pipeline it came from.

    The second case is a checkpoint from the second shard, whose file index is absolute and not the number of
    items read. A checkpoint taken before any batch is read is not covered: the C++ checkpoint call waits for a
    run and hangs before one, as it did on the previous head as well.

    Returns the number of epochs that differ.
    """
    label = f"{name}{'_shuffle' if shuffle else ''}{f'_shard{shard_id}of{num_shards}' if num_shards > 1 else ''}"
    pipe, iterator = build(path, device, policy, pad, shuffle, True, shard_id, num_shards)
    if batches:
        read_epoch(pipe, iterator, batches)
    checkpoint = pipe.checkpoint()
    expected = [read_epoch(pipe, iterator)[0]]  # The rest of epoch 0
    for _ in range(EPOCHS_AFTER_RESET):
        iterator.reset()
        expected.append(read_epoch(pipe, iterator)[0])
    del iterator

    pipe, iterator = build(path, device, policy, pad, shuffle, True, shard_id, num_shards)
    pipe.restore_checkpoint(serialized_ckpt=checkpoint)
    if not expected[0]:
        # Let the output thread mark the exhausted restored epoch finished before run()/reset()
        # so reset() is tested against the completed-epoch state rather than racing it.
        deadline = time.monotonic() + 1.0
        while not pipe.is_empty() and time.monotonic() < deadline:
            time.sleep(0.01)
    failures = 0
    for epoch in range(1 + EPOCHS_AFTER_RESET):
        if epoch:
            iterator.reset()
        names, _ = read_epoch(pipe, iterator)
        ok = names == expected[epoch]
        failures += not ok
        what = "rest of epoch 0" if epoch == 0 else f"epoch {epoch} after reset"
        print(f"{'PASS' if ok else 'FAIL'}  {label:28s} restored after {batches} batches, {what}: "
              f"{summarize(names, expected[epoch])}")
    del iterator
    return failures


def main():
    device = "cpu"
    path = DEFAULT_IMAGE_DIR
    if len(sys.argv) > 1 and sys.argv[1].lower() == "gpu":
        device = "gpu"
    if len(sys.argv) > 2:
        path = sys.argv[2]

    failures = 0
    batches_by_policy = {}
    for name, policy, pad in POLICIES:
        pipe, iterator = build(path, device, policy, pad)
        control = []
        for _ in range(1 + EPOCHS_AFTER_RESET):
            control.append(read_epoch(pipe, iterator)[0])
            iterator.reset()
        batches_per_epoch = -(-len(control[0]) // BATCH_SIZE)
        batches_by_policy[name] = batches_per_epoch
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

    for name, policy, pad in POLICIES:
        failures += check_restore(path, device, name, policy, pad)
    failures += check_restore(path, device, *POLICIES[0], shuffle=True)
    failures += check_restore(path, device, *POLICIES[0], shard_id=1, num_shards=2)
    # Final-batch checkpoint: restored epoch has 0 remaining items, followed by reset() for next epochs.
    failures += check_restore(path, device, *POLICIES[0], batches=batches_by_policy[POLICIES[0][0]])

    if failures:
        print(f"\n{failures} epoch(s) differ from the control: reset() after a partly consumed epoch left the "
              "read pointer part way through the dataset, or a restored checkpoint did not continue where it was saved")
        sys.exit(1)
    print("\nAll epochs after a reset of a partly consumed epoch, and after a checkpoint restore, match the control")


if __name__ == "__main__":
    main()
