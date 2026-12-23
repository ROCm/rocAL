#!/usr/bin/env python3
"""Raw vs reachable function coverage for the rocAL CPU+HIP union.

Reads zero-hit-functions.txt (written by union_report.py) and the union summary, classifies the
functions that no test hit into "cannot run in this environment" groups (RULES below), and writes
a table with the raw figure and the figure excluding those groups. A function that matches no
rule stays in the reachable denominator, so the reachable number is never inflated by a guess.

usage: unreachable.py --zero-functions zero-hit-functions.txt --union coverage-union.md --out reachable.md
"""
import argparse
import collections
import re
import sys

# (regex on the source path, group, reason). Keep these narrow: only code that cannot run in a
# default CPU+HIP build on a machine without rocJPEG/rocDecode/hipFile, or that is dead code.
RULES = [
    (r"rocjpeg|rocdec", "hw-decoder", "rocJPEG / rocDecode hardware decoders are not enabled in this build"),
    (r"meta_node_ssd_random_crop|node_ssd_random_crop", "dead-code",
     "the SSD random-crop meta node is never registered (commented out in rocal_api_augmentation.cpp)"),
    (r"readers/image/numpy_data_reader\.cpp", "hipfile", "hipFile GPU-direct I/O path faults on this machine"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero-functions", required=True)
    ap.add_argument("--union", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    covered = total = None
    with open(args.union) as f:
        for line in f:
            m = re.match(r"\| Functions \| (\d+) \| (\d+) \|", line)
            if m:
                covered, total = int(m.group(1)), int(m.group(2))
    if total is None:
        print("unreachable.py: no 'Functions' row in %s" % args.union, file=sys.stderr)
        return 1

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

    with open(args.out, "w") as o:
        o.write("## Raw vs reachable function coverage (union CPU+HIP)\n\n")
        o.write("| Metric | Covered | Total | % |\n|---|---|---|---|\n")
        o.write("| Functions, raw | %d | %d | %.2f |\n" % (covered, total, raw))
        o.write("| Functions, excluding the groups below | %d | %d | %.2f |\n\n" % (covered, reach_total, reach))
        o.write("Zero-hit functions: %d, of which %d are excluded as not coverable here and %d stay in the denominator.\n\n"
                % (zero, excluded, other))
        o.write("| Group | Functions | Reason |\n|---|---|---|\n")
        for g, (reason, n) in groups.items():
            o.write("| %s | %d | %s |\n" % (g, n, reason))
    print("functions: raw %.2f%%, reachable %.2f%% (%d excluded)" % (raw, reach, excluded))
    return 0


if __name__ == "__main__":
    sys.exit(main())
