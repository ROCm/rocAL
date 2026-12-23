#!/usr/bin/env python3
"""Union several llvm-cov lcov exports (e.g. CPU + HIP rocAL builds).

A source line / function counts as covered if it is hit in ANY input. A line
or function that exists in only one input (e.g. inside `#if ENABLE_HIP`) is
counted from that input only. Functions are keyed by (file, demangled-ish
name as written in the lcov FN record).

Writes a markdown summary and, optionally, a text list of functions that have
zero hits in every input.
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
                start, name = raw[3:].split(",", 1)[0], raw[3:].split(",", 1)[1]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcov", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zero-functions")
    ap.add_argument("--strip-prefix", default="")
    args = ap.parse_args()

    ulines = collections.defaultdict(dict)
    ufuncs = collections.defaultdict(dict)
    for p in args.lcov:
        l, fn = parse(p)
        for f, d in l.items():
            for ln, h in d.items():
                ulines[f][ln] = max(ulines[f].get(ln, 0), h) if ln in ulines[f] else h
                if ln in ulines[f] and h > ulines[f][ln]:
                    ulines[f][ln] = h
        for f, d in fn.items():
            for name, (start, h) in d.items():
                if name in ufuncs[f]:
                    ufuncs[f][name][1] += h
                else:
                    ufuncs[f][name] = [start, h]

    tl = sum(len(d) for d in ulines.values())
    cl = sum(1 for d in ulines.values() for h in d.values() if h > 0)
    tf = sum(len(d) for d in ufuncs.values())
    cf = sum(1 for d in ufuncs.values() for v in d.values() if v[1] > 0)

    rows = []
    for f in sorted(set(ulines) | set(ufuncs)):
        a = len(ulines[f]); b = sum(1 for h in ulines[f].values() if h > 0)
        c = len(ufuncs[f]); d = sum(1 for v in ufuncs[f].values() if v[1] > 0)
        rows.append((f, b, a, d, c))

    with open(args.out, "w") as o:
        o.write("## rocAL Code Coverage Report (union of %s)\n\n" % ", ".join(args.lcov))
        o.write("| Metric | Covered | Total | % |\n|---|---|---|---|\n")
        o.write("| Lines | %d | %d | %.2f |\n" % (cl, tl, 100.0 * cl / max(tl, 1)))
        o.write("| Functions | %d | %d | %.2f |\n\n" % (cf, tf, 100.0 * cf / max(tf, 1)))
        o.write("| File | Lines | % | Functions | % |\n|---|---|---|---|---|\n")
        for f, b, a, d, c in sorted(rows, key=lambda r: r[2] - r[1], reverse=True):
            name = f.replace(args.strip_prefix, "") if args.strip_prefix else f
            o.write("| %s | %d/%d | %.1f | %d/%d | %.1f |\n" % (
                name, b, a, 100.0 * b / max(a, 1), d, c, 100.0 * d / max(c, 1)))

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
