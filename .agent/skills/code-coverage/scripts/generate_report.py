#!/usr/bin/env python3
"""Turn an `llvm-cov export -format=text` JSON file into a markdown coverage
summary, in the same shape MIVisionX's CI "Post coverage summary" step
produces (overall Lines/Functions/Branches/Regions, then a per-file table
grouped by directory). Local-only tool - not committed, not pushed.

Usage:
  generate_report.py --json coverage.json --title "rocAL Code Coverage (HIP)" \
      --strip-prefix "rocAL/" --out coverage.md
"""
import argparse
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", required=True, help="llvm-cov export -format=text JSON file")
    ap.add_argument("--title", required=True, help="Report title, e.g. 'rocAL Code Coverage Report (HIP)'")
    ap.add_argument("--strip-prefix", action="append", default=[],
                     help="Filename prefix to strip before grouping (repeatable)")
    ap.add_argument("--out", required=True, help="Output markdown file")
    args = ap.parse_args()

    if not os.path.exists(args.json):
        with open(args.out, "w") as f:
            f.write(f"## {args.title}\n\nCoverage report generation failed - no JSON input found.\n")
        print(f"WARNING: {args.json} not found; wrote failure placeholder to {args.out}", file=sys.stderr)
        return 0

    with open(args.json) as f:
        data = json.load(f)

    totals = data.get("data", [{}])[0].get("totals", {})
    files = data.get("data", [{}])[0].get("files", [])

    lines = totals.get("lines", {})
    funcs = totals.get("functions", {})
    branches = totals.get("branches", {})
    regions = totals.get("regions", {})

    out = []
    out.append(f"## {args.title}")
    out.append("")
    out.append("### Overall Summary")
    out.append("")
    out.append("| Metric | Covered | Total | Coverage |")
    out.append("|:-------|--------:|------:|---------:|")
    out.append(f"| Lines | {lines.get('covered', 0):,} | {lines.get('count', 0):,} | **{lines.get('percent', 0):.2f}%** |")
    out.append(f"| Functions | {funcs.get('covered', 0):,} | {funcs.get('count', 0):,} | **{funcs.get('percent', 0):.2f}%** |")
    out.append(f"| Branches | {branches.get('covered', 0):,} | {branches.get('count', 0):,} | **{branches.get('percent', 0):.2f}%** |")
    out.append(f"| Regions | {regions.get('covered', 0):,} | {regions.get('count', 0):,} | **{regions.get('percent', 0):.2f}%** |")
    out.append("")

    file_data = []
    for fobj in files:
        fname = fobj.get("filename", "")
        for prefix_candidate in args.strip_prefix:
            idx = fname.find(prefix_candidate)
            if idx != -1:
                fname = fname[idx + len(prefix_candidate):]
                break

        fl = fobj.get("summary", {}).get("lines", {})
        ff = fobj.get("summary", {}).get("functions", {})
        fb = fobj.get("summary", {}).get("branches", {})

        if fl.get("count", 0) == 0 and ff.get("count", 0) == 0:
            continue

        file_data.append({
            "name": fname,
            "lines_covered": fl.get("covered", 0),
            "lines_total": fl.get("count", 0),
            "lines_pct": fl.get("percent", 0),
            "funcs_covered": ff.get("covered", 0),
            "funcs_total": ff.get("count", 0),
            "funcs_pct": ff.get("percent", 0),
            "branches_covered": fb.get("covered", 0),
            "branches_total": fb.get("count", 0),
            "branches_pct": fb.get("percent", 0),
        })

    file_data.sort(key=lambda x: x["name"])

    groups: dict = {}
    for fd in file_data:
        parts = fd["name"].split("/")
        group = parts[0] + "/" if len(parts) > 1 else ""
        groups.setdefault(group, []).append(fd)

    out.append("### File Coverage Details")
    out.append("")
    out.append("| File | Lines | Line % | Functions | Func % | Branches | Branch % |")
    out.append("|:-----|------:|-------:|----------:|-------:|---------:|---------:|")

    for group_name in sorted(groups.keys()):
        group_files = groups[group_name]
        if group_name:
            g_lc = sum(f["lines_covered"] for f in group_files)
            g_lt = sum(f["lines_total"] for f in group_files)
            g_fc = sum(f["funcs_covered"] for f in group_files)
            g_ft = sum(f["funcs_total"] for f in group_files)
            g_bc = sum(f["branches_covered"] for f in group_files)
            g_bt = sum(f["branches_total"] for f in group_files)
            g_lp = (g_lc / g_lt * 100) if g_lt > 0 else 0
            g_fp = (g_fc / g_ft * 100) if g_ft > 0 else 0
            g_bp = (g_bc / g_bt * 100) if g_bt > 0 else 0
            out.append(f"| **{group_name}** | **{g_lc}/{g_lt}** | **{g_lp:.1f}%** | **{g_fc}/{g_ft}** | **{g_fp:.1f}%** | **{g_bc}/{g_bt}** | **{g_bp:.1f}%** |")

        for fd in group_files:
            out.append(
                f"| {fd['name']} | {fd['lines_covered']}/{fd['lines_total']} | {fd['lines_pct']:.1f}% "
                f"| {fd['funcs_covered']}/{fd['funcs_total']} | {fd['funcs_pct']:.1f}% "
                f"| {fd['branches_covered']}/{fd['branches_total']} | {fd['branches_pct']:.1f}% |"
            )

    out.append("")

    with open(args.out, "w") as f:
        f.write("\n".join(out) + "\n")

    print(f"Wrote {args.out} ({lines.get('percent', 0):.2f}% line coverage)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
