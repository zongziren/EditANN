#!/usr/bin/env python3
"""Main comparison (Section 5.2): speed-up table from the test-set CSVs (reads CSVs only).

Inputs: result/main/<key>_test_<cls>_tau<t>_<part>.csv (scripts/run/main.sh parts ea / eadn / pf / pfx / pfdn / mh /
cgk / wsc; ACORN parts acorn1 (ACORN-1) and acorn_g<gamma> (ACORN-gamma, only gamma = ACG of scripts/common/config.sh
is read) and pgvector part pg when present), for the final configuration of every dataset (scripts/common/config.sh).
Methods: EditANN (rows with method 'editann'), HNSW-PF, CGK-LSH (all truncation lengths pooled into one frontier),
MinHash-LSH, ACORN-1, ACORN-gamma, pgvector (pgvector_hnsw); the exact methods ED-Pre, Witness-Scan, Witness-Scan with
the length and count tests (witness_scan_cf) and Witness-Sort are single points at their recall.
Output <speedup>: for every dataset and recall 0.90 / 0.95 / 0.99, EditANN's speed-up over every baseline
(qps ratio of the Pareto frontiers, interpolated in log qps; n/r = not reached by EditANN or the baseline), and for
EditANN at the smallest budget reaching that recall: mean latency of the queries with empty F_Q and the share of
queries with shortfall (from the per-query file). Runs on fewer than 1000 queries are marked and compared with
EditANN on the same queries.
Usage: python3 scripts/report/main.py [--dir result/main] [--speedup result/reports/speedup.md]
"""
import argparse
import csv
import glob
import os
import re
import subprocess
from collections import defaultdict

import curves as L

KEYS = ["ssh", "bgl", "proteingym", "uniprot", "oas", "gg2", "sift", "gist"]
NAME = {"ssh": "SSH", "bgl": "BGL", "proteingym": "ProteinGym", "uniprot": "UniParc", "oas": "OAS",
        "gg2": "GG2", "sift": "SIFT", "gist": "GIST"}
LABEL = {
    "editann": "EditANN",
    "hnsw_pf": "HNSW-PF",
    "acorn_gamma": "ACORN-γ",
    "acorn_1": "ACORN-1",
    "pgvector_hnsw": "pgvector",
    "cgk_lsh": "CGK-LSH",
    "minhash_lsh": "MinHash-LSH",
    "ed_pre": "ED-Pre",
    "witness_scan": "Witness-Scan",
    "witness_scan_cf": "Witness-Scan+CF",
    "witness_sort": "Witness-Sort",
}
CURVES = ("editann", "hnsw_pf", "acorn_gamma", "acorn_1", "pgvector_hnsw", "cgk_lsh", "minhash_lsh")
SINGLE = ("ed_pre", "witness_scan", "witness_scan_cf", "witness_sort")
RECALLS = (0.90, 0.95, 0.99)


def cfg(key):
    out = subprocess.run(["bash", "-c", f". scripts/common/config.sh; cfg {key}; echo $CLS; echo $TAU; echo $ACG"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return out[0].strip(), int(out[1]), int(out[2])


def method_of(r):
    m = r["method"]
    return "editann" if m.startswith("editann") else m


def load(d, key, cls, tau, acg):
    rows = []
    parts = rf"_(ea|eadn|pfx?|pfdn|mh|cgk|acorn1|acorn_g{acg}|pg|wsc)\.csv$"
    for f in sorted(glob.glob(os.path.join(d, f"{key}_test_{cls}_tau{tau}_*.csv"))):
        if not re.search(parts, f):
            continue
        rows += L.read_rows(f)
    pts, nq, inval = defaultdict(list), {}, 0
    for r in rows:
        if r["budget"] == "inf":
            continue
        m = method_of(r)
        pts[m].append((float(r["recall"]), float(r["qps"])))
        nq[m] = min(nq.get(m, 10 ** 9), int(r["queries"]))
        inval += int(r["invalid"])
    return pts, nq, inval


def ea_points_first(d, key, cls, tau, n):
    """EditANN (recall, qps) points on the first n test queries (<cell>_eaq<n>.csv of report/nonempty.py),
    used against a baseline that ran on these n queries only; None if the file does not exist."""
    f = os.path.join(d, f"{key}_test_{cls}_tau{tau}_eaq{n}.csv")
    if not os.path.exists(f):
        return None
    return [(float(r["recall"]), float(r["qps"])) for r in L.read_rows(f)
            if r["method"].startswith("editann") and r["budget"] != "inf"]


def ea_frontier_for(d, key, cls, tau, pts, nq, k):
    """EditANN frontier to compare with baseline k: on k's query set when k ran on fewer queries. Without the
    curve on these queries (<cell>_eaq<n>.csv, written by report/nonempty.py) there is no comparison: None in
    result/ (QPS over all queries), an error in result/nonempty."""
    n = nq.get(k, 1000)
    if n < nq.get("editann", 1000):
        sub = ea_points_first(d, key, cls, tau, n)
        if sub:
            return L.frontier(sub)
        if "nonempty" in d:
            raise SystemExit(f"{d}: no EditANN curve on the first {n} queries for {key} ({k}); run report/nonempty.py")
        return None
    return L.frontier(pts["editann"])


def ea_budget_stats(d, key, cls, tau, r):
    """EditANN at the smallest budget (parts ea and eadn, the grid of the curves) whose recall >= r: (budget, mean
    latency of empty-F_Q queries, shortfall share, number of empty-F_Q queries)."""
    f = os.path.join(d, f"{key}_test_{cls}_tau{tau}_ea.csv")
    pq = os.path.join(d, "pq", f"{key}_test_{cls}_tau{tau}_ea.csv")
    if not os.path.exists(pq):  # result/nonempty keeps no per-query files
        pq = os.path.join("result/main/pq", f"{key}_test_{cls}_tau{tau}_ea.csv")
    if not os.path.exists(f) or not os.path.exists(pq):
        return None
    ok = [(x, src) for src in (f, f[:-len("_ea.csv")] + "_eadn.csv") if os.path.exists(src)
          for x in L.read_rows(src) if x["method"].startswith("editann") and x["budget"] != "inf"
          and float(x["recall"]) >= r]
    if not ok:
        return None
    row, src = min(ok, key=lambda x: float(x[0]["budget"]))
    b = row["budget"]
    if src != f:
        pq = pq[:-len("_ea.csv")] + "_eadn.csv"
    q = [x for x in L.read_rows(pq) if x["method"].startswith("editann") and x["budget"] == b]
    emp = [float(x["lat_ms"]) for x in q if x["empty_fq"] == "1"]
    sf = int(row["shortfall_queries"]) / max(1, int(row["queries"]))  # queries with fewer than k_Q legal answers
    return b, (sum(emp) / len(emp) if emp else None), sf, len(emp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=f"{L.RESULTS}/main")
    ap.add_argument("--speedup", default="result/reports/speedup.md")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.speedup), exist_ok=True)
    table = []
    for key in KEYS:
        cls, tau, acg = cfg(key)
        pts, nq, inval = load(a.dir, key, cls, tau, acg)
        if "editann" not in pts:
            continue
        table.append((key, cls, tau, pts, nq, inval))
    L_ = ["# Speed-up of EditANN at fixed recall (test queries)", "",
          f"Generated by `python3 scripts/report/main.py --dir {a.dir} --speedup {a.speedup}`.",
          "Speed-up = EditANN qps / baseline qps at the same recall@10 (Pareto frontiers, log-qps interpolation; "
          "single-thread queries, warmup 1 + 3 repetitions). n/r = EditANN or the baseline does not reach that "
          "recall; '-' = no run. Exact methods (ED-Pre, Witness-Scan, Witness-Scan+CF, Witness-Sort) are compared at "
          "their own qps. 'q300' / 'q100' = that method ran on the first 300 / 100 test "
          "queries only (one run would exceed 3 hours; q100 = ACORN on gg2); its speed-up uses EditANN on the same "
          "queries. empty-F_Q ms / shortfall = EditANN at the smallest budget reaching "
          "the recall: mean latency of the queries with no legal answer, and share of queries with shortfall.", ""]
    base_cols = ["hnsw_pf", "acorn_gamma", "acorn_1", "pgvector_hnsw", "cgk_lsh", "minhash_lsh", "ed_pre", "witness_scan",
                 "witness_scan_cf", "witness_sort"]
    L_ += ["| dataset | queries | tau | recall | EditANN qps | " + " | ".join(LABEL[k] for k in base_cols)
           + " | EditANN B | empty-F_Q ms (n) | shortfall | invalid |",
           "|" + "---|" * (9 + len(base_cols))]
    for key, cls, tau, pts, nq, inval in table:
        fr = {k: L.frontier(v) for k, v in pts.items()}
        for r in RECALLS:
            ea = L.qps_at(fr["editann"], r)
            cells = []
            for k in base_cols:
                if k not in pts:
                    cells.append("-")
                    continue
                if k in SINGLE:
                    rec = max(x for x, _ in pts[k])
                    bq = max(q for _, q in pts[k]) if rec >= r - 1e-12 else None
                else:
                    bq = L.qps_at(fr[k], r)
                efr = ea_frontier_for(a.dir, key, cls, tau, pts, nq, k)  # same query set as k
                note = f" (q{nq[k]})" if nq.get(k, 1000) < 1000 else ""
                if efr is None:
                    cells.append("-" + note)
                    continue
                eak = L.qps_at(efr, r)
                cells.append("n/r" + note if eak is None or bq is None else f"{eak / bq:.2f}{note}")
            st = ea_budget_stats(a.dir, key, cls, tau, r)
            sb = "-" if not st else st[0]
            se = "-" if not st or st[1] is None else f"{st[1]:.3f} ({st[3]})"
            ss = "-" if not st else f"{st[2]:.3f}"
            L_.append(f"| {NAME[key]} | {cls} | {tau} | {r:.2f} | "
                      f"{'n/r' if ea is None else f'{ea:.0f}'} | " + " | ".join(cells) + f" | {sb} | {se} | {ss} | {inval} |")
    with open(a.speedup, "w") as f:
        f.write("\n".join(L_) + "\n")
    print(f"wrote {a.speedup} ({len(table)} cells)")


if __name__ == "__main__":
    main()
