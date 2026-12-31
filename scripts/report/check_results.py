#!/usr/bin/env python3
"""Checks the published results of the paper (paper_results/) against each other (reads result files only).

  1. per_query -> runs/main: queries, empty F_Q, recall and QPS of every timed row of the main comparison, recomputed from
     the latency and recall of each query (QPS and recall over the queries with nonempty F_Q).
  2. runs -> tables: the QPS of EditANN and HNSW-PF at recall 0.90 / 0.95 and the speed-ups of Section 5.2 (Figure 4),
     Table 3 (k) and Table 4 (ablation), recomputed from the rows of runs/ with the curves of the reports.
  3. invalid answers over all rows of runs/ (expected: 0).
Usage: python3 scripts/report/check_results.py [--dir paper_results]
"""
import argparse
import csv
import glob
import gzip
import io
import os
import sys
from collections import defaultdict

import curves as L

KEY = ("tag", "method", "budget", "use_certs", "entry_k")
NAME = {"ssh": "SSH", "bgl": "BGL", "proteingym": "ProteinGym", "uniprot": "UniParc", "oas": "OAS",
        "gg2": "GG2", "sift": "SIFT", "gist": "GIST"}
LABEL = {"hnsw_pf": "HNSW-PF", "pgvector_hnsw": "pgvector", "acorn_1": "ACORN-1", "acorn_gamma": "ACORN-gamma",
         "cgk_lsh": "CGK-LSH", "minhash_lsh": "MinHash-LSH", "ed_pre": "ED-Pre", "witness_scan": "Witness-Scan",
         "witness_scan_cf": "Witness-Scan+CF", "witness_sort": "Witness-Sort"}
VARIANT = {"Fixed positions, not optimized": "fixed", "Random positions, not optimized": "random",
           "Lowest-frequency positions, not optimized": "freq", "Compatible sharing (lambda_g) removed": "g0",
           "Incompatible sharing (lambda_b) removed": "b0", "Group load (lambda_f) removed": "f0",
           "Connectivity repair (lambda_c) removed": "c0", "Backbone only (R=0)": "skel",
           "No graph, budgeted verification": "gfb", "No certificates": "nocert"}
STATE = {"bgl": (1, 1), "uniprot": (1, 0), "oas": (0, 0), "sift": (1, 1)}  # candidate-first order, additional starts
SEARCH = {(0, 0): "plain", (1, 0): "cf", (0, 1): "start", (1, 1): "cf_start"}


def frontier(rows, method):
    return L.frontier([(float(r["recall"]), float(r["qps"])) for r in rows
                       if r["budget"] != "inf" and L.method_of(r) == method])


def close(got, want, tol):
    if got is None or want in ("n/r", ""):
        return got is None and want in ("n/r", "")
    return abs(got - float(want)) <= tol


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="paper_results")
    d = ap.parse_args().dir
    n, bad = defaultdict(int), []

    def check(what, name, got, want, tol):
        n[what] += 1
        if not close(got, want, tol):
            bad.append(f"{what}: {name}: recomputed {got}, file {want}")

    # 1. per-query files
    for f in sorted(glob.glob(f"{d}/per_query/main/*.csv.gz")):
        q = defaultdict(list)
        with gzip.open(f, "rb") as fi:
            for r in csv.DictReader(io.TextIOWrapper(fi)):
                q[tuple((r.get(k) or "-") for k in KEY)].append((float(r["lat_ms"]), float(r["recall"]), r["empty_fq"] == "1"))
        base = os.path.basename(f)[:-3]
        for r in L.read_rows(f"{d}/runs/main/{base}"):
            k = tuple((r.get(x) or "-") for x in KEY)
            v = [x for x in q[k] if not x[2]]
            w = "main comparison, per-query files"
            check(w, f"{base} {k} queries", len(q[k]), r["queries"], 0)
            check(w, f"{base} {k} empty F_Q", len(q[k]) - len(v), r["empty_fq"], 0)
            check(w, f"{base} {k} recall", sum(x[1] for x in v) / len(v), r["recall"], 2e-6)
            check(w, f"{base} {k} qps", 1000 * len(v) / sum(x[0] for x in v), r["qps"], 1e-3)

    # 2. tables
    cells = defaultdict(list)
    for f in sorted(glob.glob(f"{d}/runs/main/*.csv")):
        key, part = os.path.basename(f).split("_", 1)[0], os.path.basename(f)[:-4].rsplit("_", 1)[1]
        if part in ("ead", "eaw", "dd") or part.startswith("eaq"):
            continue
        cells[key] += L.read_rows(f)
    for r in L.read_rows(f"{d}/tables/sec5.2_speedups.csv"):
        if r["comparison"] != "main":
            continue
        key = {v: k for k, v in NAME.items()}[r["dataset"]]
        m = {v: k for k, v in LABEL.items()}[r["baseline"]]
        ea = frontier(cells[key], "editann")
        if r["queries"] != "1000":
            ea = frontier(L.read_rows(glob.glob(f"{d}/runs/main/{key}_test_*_eaq{r['queries']}.csv")[0]), "editann")
        fr = frontier(cells[key], m)
        for x in ("0.90", "0.95"):
            a, b = L.qps_at(ea, float(x)), L.qps_at(fr, float(x))
            check("Section 5.2", f"{r['dataset']} {r['baseline']} @{x}", None if a is None or b is None else a / b,
                  r[f"speedup@{x}"], 6e-5)
    for r in L.read_rows(f"{d}/tables/table3_k.csv"):
        key = {v: k for k, v in NAME.items()}[r["dataset"]]
        rows = cells[key] if r["k"] == "10" else [x for f in glob.glob(f"{d}/runs/k/{key}_k{r['k']}*.csv") for x in L.read_rows(f)
                                                  if x["k"] == r["k"]]
        for m in ("editann", "hnsw_pf"):
            for x in ("0.90", "0.95"):
                check("Table 3", f"{r['dataset']} k={r['k']} {m} @{x}", L.qps_at(frontier(rows, m), float(x)), r[f"{m}_qps@{x}"], 0.051)
    for r in L.read_rows(f"{d}/tables/table4_ablation.csv"):
        key = {v: k for k, v in NAME.items()}[r["dataset"]]
        v = VARIANT.get(r["variant"])
        if v is None:
            i = 0 if r["variant"] == "Candidate-first order" else 1
            v = SEARCH[tuple(1 - s if j == i else s for j, s in enumerate(STATE[key]))]
        rows = L.read_rows(f"{d}/runs/ablation/{key}_{v}.csv")
        ref = frontier(L.read_rows(f"{d}/runs/ablation/{key}_main.csv"), "editann")
        m = "witness_sort_budget" if v == "gfb" else "editann"
        for x in ("0.90", "0.95"):
            a = L.qps_at(frontier(rows, m), float(x))
            check("Table 4", f"{r['dataset']} {r['variant']} @{x}", None if a is None else a / L.qps_at(ref, float(x)),
                  r[f"relative_qps@{x}"], 6e-5)

    # 3. legality
    inv = 0
    for f in glob.glob(f"{d}/runs/*/*.csv"):
        for r in L.read_rows(f):
            if r.get("invalid"):
                n["rows with an invalid count"] += 1
                inv += int(r["invalid"])
    for w, c in n.items():
        print(f"{w}: {c} values")
    print(f"invalid answers: {inv}; mismatches: {len(bad)}")
    for b in bad[:50]:
        print("  " + b)
    sys.exit(1 if bad or inv else 0)


if __name__ == "__main__":
    main()
