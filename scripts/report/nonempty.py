#!/usr/bin/env python3
"""QPS over the queries with nonempty F_Q, as reported in the paper (reads result files only).

Recall is averaged over the queries with nonempty F_Q; this script computes QPS and mean latency over the
same queries. Every benchmark CSV under result/{main, edit_ops, edit_ops_large, tau, tau_large, k, ablation,
sweep} whose per-query file <dir>/pq/<name>.csv exists is copied to result/nonempty/<same path> with, per
row (matched on tag, method, budget, use_certs, entry_k):
  qps     = 1000 * (number of queries with nonempty F_Q) / (sum of their mean latencies over the measured passes)
  mean_ms = mean latency over the same queries
and the previous values kept as qps_all / mean_ms_all. Only the CSVs that carry no timing used for QPS have no
per-query file and are copied unchanged (NO_PQ: the detailed-timing parts ead and eaddn, the work-count part eaw,
and the index-build CSVs *_build.csv); for any other CSV a missing per-query file is an error. Checks (an error stops the
script): per row, the per-query file holds every query 0..queries-1 exactly once; within a main-comparison cell
(<key>_test_<set>_tau<t>), every file agrees on which queries have an empty F_Q. Manifests (*.txt) are copied as
they are.
Same query set: when a baseline of a main-comparison cell ran on the first n < 1000 test queries, the EditANN
rows of that cell (parts ea and eadn) restricted to the same n queries are written to <cell>_eaq<n>.csv, and
report/main.py uses them for that baseline's speed-up.
In these files recall, QPS, latency, queries and empty_fq are over the n queries; the work counters are still means
over all queries of the run (part eaw has the counters of the first n queries).
Usage: python3 scripts/report/nonempty.py
"""
import csv
import glob
import os
import re
import shutil
from collections import defaultdict

SRC, DST = "result", "result/nonempty"
DIRS = ["main", "edit_ops", "edit_ops_large", "tau", "tau_large", "k", "ablation", "sweep"]
KEY = ("tag", "method", "budget", "use_certs", "entry_k")
NO_PQ = re.compile(r"_(ead|eaddn|eaw|build)\.csv$")  # no timing used for QPS


def key_of(r):
    """Row key; a column missing from a file (pgvector has no use_certs) counts as '-'."""
    return tuple((r.get(k) or "-") for k in KEY)


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def per_query(path):
    """{row key: {query: (mean latency ms, recall, empty F_Q)}}"""
    idx = defaultdict(dict)
    for r in read(path):
        k, q = key_of(r), int(r["query"])
        if q in idx[k]:
            raise SystemExit(f"{path}: query {q} appears twice for {k}")
        idx[k][q] = (float(r["lat_ms"]), float(r["recall"]), r["empty_fq"] == "1")
    return idx


def check(path, rows, idx, empty):
    """Every row has per-query rows for exactly the queries 0..queries-1; the empty-F_Q flags agree with the other
    files of the same main-comparison cell (empty: {(cell, query): flag})."""
    m = re.match(r"(.+_tau\d+)_", os.path.basename(path)) if "/main/" in path else None
    for r in rows:
        qs = idx.get(key_of(r))
        n = int(r["queries"])
        if qs is None or set(qs) != set(range(n)):
            raise SystemExit(f"{path}: per-query rows of {key_of(r)} do not cover the queries 0..{n - 1} "
                             f"({0 if qs is None else len(qs)} rows)")
        if m:
            for q, v in qs.items():
                if empty.setdefault((m.group(1), q), v[2]) != v[2]:
                    raise SystemExit(f"{path}: empty-F_Q flag of query {q} differs from another file of the cell")


def recompute(rows, idx, n=None):
    """Rows with qps / mean_ms over the nonempty queries (of the first n queries when n is given)."""
    out = []
    for r in rows:
        qs = idx.get(key_of(r))
        if qs is None:
            raise SystemExit(f"no per-query rows for {key_of(r)}")
        sel = [q for q in qs if (n is None or q < n) and not qs[q][2]]
        lat = sum(qs[q][0] for q in sel)
        r = dict(r)
        r["qps_all"], r["mean_ms_all"] = r["qps"], r["mean_ms"]
        r["qps"] = f"{1000.0 * len(sel) / lat:.3f}" if lat > 0 else "0"
        r["mean_ms"] = f"{lat / len(sel):.4f}" if sel else "0"
        if n is not None:
            r["recall"] = f"{sum(qs[q][1] for q in sel) / len(sel):.6f}" if sel else "0"
            some = [q for q in qs if q < n]
            tot = sum(qs[q][0] for q in some)
            r["queries"], r["empty_fq"] = str(len(some)), str(len(some) - len(sel))
            r["qps_all"], r["mean_ms_all"] = f"{1000.0 * len(some) / tot:.3f}", f"{tot / len(some):.4f}"
        out.append(r)
    return out


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    written, plain, empty = 0, [], {}
    for d in DIRS:
        for f in sorted(glob.glob(f"{SRC}/{d}/*.csv")):
            rows = read(f)
            if not rows:
                continue
            name = os.path.basename(f)
            pq = f"{SRC}/{d}/pq/{name}"
            if os.path.exists(pq):
                idx = per_query(pq)
                check(f, rows, idx, empty)
                write(f"{DST}/{d}/{name}", recompute(rows, idx))
            elif NO_PQ.search(name):
                write(f"{DST}/{d}/{name}", rows)
                plain.append(f"{d}/{name}")
            else:
                raise SystemExit(f"{f}: no per-query file {pq} (rerun the job that wrote it)")
            written += 1
        for f in glob.glob(f"{SRC}/{d}/*.txt"):
            os.makedirs(f"{DST}/{d}", exist_ok=True)
            shutil.copyfile(f, f"{DST}/{d}/{os.path.basename(f)}")
    for f in sorted(glob.glob(f"{SRC}/main/*_ea.csv")):
        cell = f[:-len("_ea.csv")]
        ns = {int(r["queries"]) for g in glob.glob(cell + "_*.csv") if re.search(r"_(pfx?|mh|cgk|pg|acorn1|acorn_g\d+)\.csv$", g)
              for r in read(g) if int(r["queries"]) < 1000}
        if not ns:
            continue
        # the main budget grid (_ea) and the extra budgets (_eadn), as in the full EditANN curve
        idx, rows = defaultdict(dict), []
        for part in (f, cell + "_eadn.csv"):
            if not os.path.exists(part):
                continue
            pq = f"{SRC}/main/pq/{os.path.basename(part)}"
            if not os.path.exists(pq):
                raise SystemExit(f"{part}: no per-query file for the first-n curve")
            for kk, v in per_query(pq).items():
                idx[kk].update(v)
            rows += [r for r in read(part) if r["method"].startswith("editann")]
        for n in sorted(ns):
            write(f"{DST}/main/{os.path.basename(cell)}_eaq{n}.csv", recompute(rows, idx, n))
    os.makedirs(DST, exist_ok=True)
    with open(f"{DST}/README.md", "w") as fo:
        fo.write("Generated by `python3 scripts/report/nonempty.py` (see its docstring). QPS and mean latency are "
                 "over the queries with nonempty F_Q. Copied without change (no per-query file):\n\n" +
                 "\n".join(f"- {p}" for p in plain) + "\n")
    print(f"wrote {written} CSVs to {DST}; {len(plain)} without per-query file")


if __name__ == "__main__":
    main()
