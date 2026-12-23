#!/usr/bin/env python3
"""Union of several llvm-cov lcov exports (the rocAL CPU and HIP builds) on stdout.

rocAL selects the backend at build time, so each backend is a separate binary and a source line or
function only exists in the build whose `#if ENABLE_HIP` side contains it. A line or function counts as
covered if it is hit in ANY input; one that exists in a single input is counted from that input only.
Functions are keyed by (file, name as written in the lcov FN record), i.e. per instantiation.

usage: union_report.py --lcov cpu.lcov --lcov hip.lcov [--zero-functions zero-hit-functions.txt] [--top N]
Prints the totals (and the N files with the most uncovered lines); --zero-functions writes the functions
that no input hit, one "<file>:<line> <symbol>" per line (input of fn_gaps.py and unreachable.py).
"""
import argparse
import collections
import sys


def parse(path):
    lines = collections.defaultdict(dict)   # file -> {line: hits}
    funcs = collections.defaultdict(dict)   # file -> {name: [start_line, hits]}
    cur = None
    fn_start = {}
    with open(path) as f:
        for raw in f:
            raw = raw.rstrip("\n")
            if raw.startswith("SF:"):
                cur = raw[3:]
                fn_start = {}
            elif raw.startswith("FN:"):
                start, name = raw[3:].split(",", 1)
                fn_start[name] = int(start)
                funcs[cur].setdefault(name, [int(start), 0])
            elif raw.startswith("FNDA:"):
                hits, name = raw[5:].split(",", 1)
                funcs[cur].setdefault(name, [fn_start.get(name, 0), 0])
                funcs[cur][name][1] += int(hits)
            elif raw.startswith("DA:"):
                ln, hits = raw[3:].split(",")[:2]
                lines[cur][int(ln)] = lines[cur].get(int(ln), 0) + int(hits)
    return lines, funcs


def union(paths):
    """Return (lines, funcs): file -> {line: max hits} and file -> {name: [start, summed hits]}."""
    ulines = collections.defaultdict(dict)
    ufuncs = collections.defaultdict(dict)
    for p in paths:
        lines, funcs = parse(p)
        for f, d in lines.items():
            for ln, h in d.items():
                ulines[f][ln] = max(ulines[f].get(ln, 0), h)
        for f, d in funcs.items():
            for name, (start, h) in d.items():
                if name in ufuncs[f]:
                    ufuncs[f][name][1] += h
                else:
                    ufuncs[f][name] = [start, h]
    return ulines, ufuncs


def totals(ulines, ufuncs):
    tl = sum(len(d) for d in ulines.values())
    cl = sum(1 for d in ulines.values() for h in d.values() if h > 0)
    tf = sum(len(d) for d in ufuncs.values())
    cf = sum(1 for d in ufuncs.values() for v in d.values() if v[1] > 0)
    return cl, tl, cf, tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcov", action="append", required=True)
    ap.add_argument("--zero-functions")
    ap.add_argument("--top", type=int, default=0, help="also list the N files with the most uncovered lines")
    args = ap.parse_args()

    ulines, ufuncs = union(args.lcov)
    cl, tl, cf, tf = totals(ulines, ufuncs)
    if args.top:
        rows = sorted(((sum(1 for h in d.values() if h == 0), f) for f, d in ulines.items()), reverse=True)
        for miss, f in rows[:args.top]:
            print("%6d uncovered lines  %s" % (miss, f))
    if args.zero_functions:
        with open(args.zero_functions, "w") as z:
            for f in sorted(ufuncs):
                for name, (start, h) in sorted(ufuncs[f].items(), key=lambda kv: kv[1][0]):
                    if h == 0:
                        z.write("%s:%d %s\n" % (f, start, name))
    print("union: lines %d/%d (%.2f%%), functions %d/%d (%.2f%%)" % (
        cl, tl, 100.0 * cl / max(tl, 1), cf, tf, 100.0 * cf / max(tf, 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
