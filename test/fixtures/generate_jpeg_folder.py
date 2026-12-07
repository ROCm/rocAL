#!/usr/bin/env python3
"""Generates a small, deterministic folder of JPEG images for the Phase 1 GTest op suite
(test/cpp_api/).

Per the revamp plan (rocal-test-suite-revamp-plan.md, Sec 3.2 "Input data: synthetic from the
start, in this phase" and Sec 2.5 "Test data: generate, do not host"), op tests should not depend
on ROCAL_DATA_PATH / MIVisionX-data at all. A differential test against rppt_* does not care what
the image depicts -- it cares about covering value ranges and geometry -- so the patterns below
are deliberately synthetic, not photographs:

  - flat fields at 0 and 255, to catch clamping and saturation errors
  - horizontal and vertical gradients, to catch layout and stride mix-ups
  - a per-channel distinct constant, to catch channel-order and PKD/PLN confusion

Every image is generated at exactly WIDTH x HEIGHT (default 48x36, matching the suite's default
TestConfig size) so rocalJpegFileSource's decode size policy is a non-issue: the images are
already the size the test grid asks for, there is nothing to up/downscale during decode.

Usage: generate_jpeg_folder.py <output_dir> [--width 48] [--height 36] [--grayscale]
                                [--num-classes N] [--images-per-class M]

The folder this writes is a flat directory of labeled JPEGs, suitable for rocalCreateLabelReader
+ rocalJpegFileSource (reader_type's "default: IMAGE READER" case in the legacy unit_tests.cpp)
-- rocAL's plain file-source reader labels every sample by its enclosing subdirectory name, so
one subdirectory ("class_0") is created and every image placed inside it.

--num-classes/--images-per-class (port_21_legacy_ctest_entries plan): the single-class, 5-image
default above is sized for the op-vs-RPP-oracle suite's one-shot pixel comparisons. The pipeline-
lifecycle tests (basic_test/dataloader_multithread/serialization_test/checkpoint ports) instead
need a *multi-class, exactly-known-count* fixture, to make assertions like "epoch processes
exactly N images" or "two shards partition the dataset with no overlap" precise -- and need it
small and synthetic rather than a real photo dataset, for the same decode-speed reason the op
suite's fixture is synthetic (see TESTING.md). Passing --num-classes/--images-per-class switches
into that mode: each class gets its own subdirectory (class_0, class_1, ...) with
--images-per-class deterministically-generated, distinguishable-by-content images
(img_00.jpg, img_01.jpg, ...). Omitting both leaves the original single-class/5-image behavior
byte-for-byte unchanged, so the existing op-suite fixture calls are unaffected.
"""
import argparse
import os
import sys

from PIL import Image


def make_images(width: int, height: int, grayscale: bool):
    """Returns a list of (filename, PIL.Image) pairs covering the patterns above."""
    mode = "L" if grayscale else "RGB"
    images = []

    # Flat fields: catch clamping/saturation at both ends of the value range.
    images.append(("flat_000.jpg", Image.new(mode, (width, height), 0)))
    images.append(("flat_255.jpg", Image.new(mode, (width, height), 255)))

    # Horizontal gradient: value varies along x only. Catches row/stride mix-ups.
    hgrad = Image.new(mode, (width, height))
    px = hgrad.load()
    for y in range(height):
        for x in range(width):
            v = int(255 * x / max(1, width - 1))
            px[x, y] = v if grayscale else (v, v, v)
    images.append(("gradient_h.jpg", hgrad))

    # Vertical gradient: value varies along y only. Catches column/stride mix-ups.
    vgrad = Image.new(mode, (width, height))
    px = vgrad.load()
    for y in range(height):
        for x in range(width):
            v = int(255 * y / max(1, height - 1))
            px[x, y] = v if grayscale else (v, v, v)
    images.append(("gradient_v.jpg", vgrad))

    # Per-channel distinct constant: catches channel-order (RGB vs BGR) and packed/planar
    # confusion. Grayscale has only one channel, so this pattern degenerates to a mid-grey flat
    # field for it -- still generated, for a uniform fixture set across both color modes.
    if grayscale:
        images.append(("channels.jpg", Image.new(mode, (width, height), 128)))
    else:
        images.append(("channels.jpg", Image.new(mode, (width, height), (60, 140, 220))))

    return images


def make_class_images(width: int, height: int, grayscale: bool, class_index: int, count: int):
    """Returns `count` (filename, PIL.Image) pairs for one class of a multi-class pipeline
    fixture. Each image is a flat field at a value that deterministically depends on both
    `class_index` and its index within the class, so (a) every image in the whole fixture is
    byte-distinguishable from every other (useful when eyeballing a failure), and (b) re-running
    the generator with the same arguments always reproduces the identical fixture -- same
    determinism rationale as make_images above, just parameterized instead of a fixed set of
    five named patterns.

    Filenames are globally unique across the WHOLE fixture (class{class_index}_img{i}.jpg), not
    just within one class's subfolder: rocAL's image-name readback (rocalGetImageName) is used by
    several pipeline-lifecycle tests to tell samples apart (e.g. "did every shard see a disjoint
    set of samples"), and some readers report it relative to the dataset root rather than
    relative to each sample's own class subfolder. A per-class-only name like "img_00.jpg" would
    then collide across every class, making otherwise-distinguishable samples look identical to
    any test keyed on that name -- a fixture-correctness bug, not something those tests should
    need to work around.
    """
    mode = "L" if grayscale else "RGB"
    images = []
    for i in range(count):
        value = (class_index * 85 + i * 29) % 256
        if grayscale:
            fill = value
        else:
            fill = (value, (value + 85) % 256, (value + 170) % 256)
        images.append((f"class{class_index}_img{i:02d}.jpg", Image.new(mode, (width, height), fill)))
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--height", type=int, default=36)
    parser.add_argument("--grayscale", action="store_true",
                        help="write 1-channel JPEGs instead of 3-channel RGB")
    parser.add_argument("--num-classes", type=int, default=0,
                        help="multi-class pipeline-fixture mode: number of class_N subfolders")
    parser.add_argument("--images-per-class", type=int, default=0,
                        help="multi-class pipeline-fixture mode: images written per class_N")
    args = parser.parse_args()

    total_bytes = 0
    total_images = 0

    if args.num_classes > 0 or args.images_per_class > 0:
        if args.num_classes <= 0 or args.images_per_class <= 0:
            print("generate_jpeg_folder: --num-classes and --images-per-class must both be "
                  "given together and > 0", file=sys.stderr)
            sys.exit(1)
        for class_index in range(args.num_classes):
            class_dir = os.path.join(args.output_dir, f"class_{class_index}")
            os.makedirs(class_dir, exist_ok=True)
            images = make_class_images(args.width, args.height, args.grayscale, class_index,
                                       args.images_per_class)
            for name, img in images:
                path = os.path.join(class_dir, name)
                img.save(path, "JPEG", quality=100, subsampling=0)
                total_bytes += os.path.getsize(path)
            total_images += len(images)
        print(f"generate_jpeg_folder: wrote {total_images} images across {args.num_classes} "
              f"classes ({total_bytes} bytes) to {args.output_dir}", file=sys.stderr)
        return

    class_dir = os.path.join(args.output_dir, "class_0")
    os.makedirs(class_dir, exist_ok=True)

    for name, img in make_images(args.width, args.height, args.grayscale):
        path = os.path.join(class_dir, name)
        # quality=100 + subsampling=0 (4:4:4, no chroma subsampling) to keep JPEG's own lossy
        # compression from adding noise on top of the patterns above -- the point is
        # deterministic, exactly-reproducible pixel values once decoded.
        img.save(path, "JPEG", quality=100, subsampling=0)
        total_bytes += os.path.getsize(path)

    print(f"generate_jpeg_folder: wrote {len(os.listdir(class_dir))} images "
          f"({total_bytes} bytes) to {class_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
