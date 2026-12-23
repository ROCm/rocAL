#!/usr/bin/env python3
"""Raw vs reachable function coverage for the rocAL CPU+HIP union.

Reads the per-backend lcov exports (same union as union_report.py) and zero-hit-functions.txt (written
by union_report.py), classifies the functions that no test hit into "cannot run in this environment"
groups (RULES below) and prints the raw figure and the figure excluding those groups. A function that
matches no rule stays in the reachable denominator, so the reachable number is never inflated by a guess.

usage: unreachable.py --lcov cpu.lcov --lcov hip.lcov --zero-functions zero-hit-functions.txt
"""
import argparse
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from union_report import totals, union  # noqa: E402

# (regex on the source path, group, reason). Keep these narrow: only code that cannot run in a
# default CPU+HIP build on a machine without rocJPEG/rocDecode/hipFile, or that is dead code.
RULES = [
    (r"rocjpeg|rocdec", "hw-decoder", "rocJPEG / rocDecode hardware decoders are not enabled in this build"),
    (r"meta_node_ssd_random_crop", "dead-code",
     "the SSD random-crop meta node is never registered (commented out in rocal_api_augmentation.cpp)"),
    (r"readers/image/numpy_data_reader\.cpp", "hipfile", "hipFile GPU-direct I/O path faults on this machine"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero-functions", required=True)
    ap.add_argument("--lcov", action="append", required=True)
    args = ap.parse_args()

    _, _, covered, total = totals(*union(args.lcov))

    groups = collections.OrderedDict()
    other = 0
    with open(args.zero_functions) as f:
        for line in f:
            loc = line.split(" ", 1)[0]
            path = loc.rsplit(":", 1)[0]
            for pat, group, reason in RULES:
                if re.search(pat, path):
                    groups.setdefault(group, [reason, 0])[1] += 1
                    break
            else:
                other += 1
    zero = other + sum(v[1] for v in groups.values())
    excluded = sum(v[1] for v in groups.values())
    raw = 100.0 * covered / total
    reach_total = total - excluded
    reach = 100.0 * covered / reach_total

    print("zero-hit functions: %d, %d excluded as not coverable here, %d stay in the denominator" % (zero, excluded, other))
    for g, (reason, n) in groups.items():
        print("  %-11s %3d  %s" % (g, n, reason))
    print("functions, raw:        %d/%d (%.2f%%)" % (covered, total, raw))
    print("functions, reachable:  %d/%d (%.2f%%)" % (covered, reach_total, reach))
    return 0


if __name__ == "__main__":
    sys.exit(main())
