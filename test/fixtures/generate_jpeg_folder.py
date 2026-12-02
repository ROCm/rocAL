#!/usr/bin/env python3
"""Generates a small, deterministic folder of JPEG images for the Phase 1 GTest op suite
(test/cpp/).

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

The folder this writes is a flat directory of labeled JPEGs, suitable for rocalCreateLabelReader
+ rocalJpegFileSource (reader_type's "default: IMAGE READER" case in the legacy unit_tests.cpp)
-- rocAL's plain file-source reader labels every sample by its enclosing subdirectory name, so
one subdirectory ("class_0") is created and every image placed inside it.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--height", type=int, default=36)
    parser.add_argument("--grayscale", action="store_true",
                        help="write 1-channel JPEGs instead of 3-channel RGB")
    args = parser.parse_args()

    class_dir = os.path.join(args.output_dir, "class_0")
    os.makedirs(class_dir, exist_ok=True)

    total_bytes = 0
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
