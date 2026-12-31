#!/usr/bin/env python3
"""Extra search parameters near the target recalls of the main comparison (reads result files only).

For one dataset key: for EditANN (budgets B of part ea) and HNSW-PF
(K_max of parts pf and pfx), find for each target recall r in {0.90, 0.95} the largest grid value whose
recall is below r and the smallest whose recall reaches r, and print three values between them, spaced
geometrically and rounded to integers (values already measured are dropped). Nothing is printed when the
method does not reach r. Pass the list as XB to scripts/run/main.sh (part pfdn; for EditANN the grid of part ea is
already dense, and the paper uses no extra budgets).
With a third argument k, the values are chosen from result/k/<key>_k<k>.csv (scripts/run/k.sh, stage dn).
Usage: python3 scripts/run/extra_budgets.py <key> <ea|pf> [k]
"""
import csv
import glob
import subprocess
import sys

TARGETS = (0.90, 0.95)


def cfg(key):
    out = subprocess.run(["bash", "-c", f". scripts/common/config.sh; cfg {key}; echo $CLS; echo $TAU"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return out[0].split()[0], int(out[1])


def main():
    key, which = sys.argv[1], sys.argv[2]
    cls, tau = cfg(key)
    base = f"result/main/{key}_test_{cls}_tau{tau}"
    files = [f"{base}_ea.csv"] if which == "ea" else [f"{base}_pf.csv"] + glob.glob(f"{base}_pfx.csv")
    if len(sys.argv) > 3:
        files = [f"result/k/{key}_k{sys.argv[3]}.csv"]
    want = ("editann", "editann_ge") if which == "ea" else ("hnsw_pf",)
    best = {}
    for f in files:
        for r in csv.DictReader(open(f)):
            if r["method"] in want and r["budget"] != "inf":
                b = int(r["budget"])
                best[b] = max(best.get(b, 0.0), float(r["recall"]))
    grid = sorted(best)
    extra = set()
    for t in TARGETS:
        hi = next((b for b in grid if best[b] >= t), None)
        lo = max((b for b in grid if best[b] < t and (hi is None or b < hi)), default=None)
        if hi is None or lo is None:
            continue
        for i in (1, 2, 3):
            v = round(lo * (hi / lo) ** (i / 4))
            if lo < v < hi and v not in best:
                extra.add(v)
    print(",".join(str(v) for v in sorted(extra)))


if __name__ == "__main__":
    main()
