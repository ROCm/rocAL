#!/usr/bin/env python3
"""List the functions that no test hit, per file, with demangled names.

usage: fn_gaps.py [--zero-functions $COV_OUT/report/zero-hit-functions.txt] [--file SUBSTR] [--top N]
Prints the files with the most zero-hit functions first. Needs c++filt for readable names (optional).
"""
import argparse
import collections
import os
import shutil
import subprocess
import sys


def demangle(names):
    exe = shutil.which("c++filt")
    if not exe or not names:
        return names
    out = subprocess.run([exe], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    return out if len(out) == len(names) else names


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "report", "zero-hit-functions.txt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero-functions", default=os.path.normpath(default))
    ap.add_argument("--file", default="", help="only files whose path contains this substring")
    ap.add_argument("--top", type=int, default=0, help="only the N files with the most gaps")
    args = ap.parse_args()

    by_file = collections.OrderedDict()
    with open(args.zero_functions) as f:
        for line in f:
            loc, sym = line.rstrip("\n").split(" ", 1)
            path, ln = loc.rsplit(":", 1)
            sym = sym.split(":", 1)[1] if sym.startswith("register.cpp:") else sym
            if args.file in path:
                by_file.setdefault(path, []).append((int(ln), sym))
    items = sorted(by_file.items(), key=lambda kv: -len(kv[1]))
    if args.top:
        items = items[:args.top]
    print("%d files, %d functions with zero hits" % (len(by_file), sum(len(v) for v in by_file.values())))
    for path, fns in items:
        print("\n%s  (%d)" % (path, len(fns)))
        for (ln, _), name in zip(fns, demangle([s for _, s in fns])):
            print("  %6d  %s" % (ln, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
