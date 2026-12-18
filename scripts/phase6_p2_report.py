#!/usr/bin/env python3
"""Main comparison (Section 5.2): main figure and speed-up table from the test-set CSVs (reads CSVs only).

Inputs: result/phase6/p2/<key>_test_<cls>_tau<t>_<part>.csv (scripts/phase6_p2_jobs.sh parts ea / pf / mh / cgk; part pfx =
extra HNSW-PF points K = 200000 / 300000 on ssh, sift, gist, merged into the HNSW-PF curve;
ACORN parts acorn1 (ACORN-1) / acorn (ACORN-gamma) and pgvector part pg when present), for the final configuration of every dataset
(scripts/phase6_cfg.sh).
Curves: EditANN (rows with method 'editann', budgets as budget column), HNSW-PF, CGK-LSH (all truncation
lengths pooled into one frontier), MinHash-LSH, ACORN-1, ACORN-gamma, pgvector (pgvector_hnsw); ED-Pre and
Witness-Scan are single points at their recall. Each curve is the Pareto frontier of its points, drawn on recall [--xmin (0.6), 1].
Outputs:
  <fig>_qps.{png,pdf}     QPS (single thread), linear axis
  <fig>_lat.{png,pdf}     mean latency (ms), linear axis
  <fig>_latlog.{png,pdf}  mean latency (ms), log axis
  (one panel per dataset, the selected query class; title = dataset name; x axis from the points shown)
  <speedup>               for every (dataset, class) and recall 0.90 / 0.95 / 0.99: EditANN's speed-up over
                          every baseline (qps ratio, frontiers interpolated in log qps; n/r = not reached by
                          EditANN or the baseline), and for EditANN at the smallest budget reaching that
                          recall: mean latency of the queries with empty F_Q and the share of queries with
                          shortfall (from the per-query file). Runs on fewer than 1000 queries are marked.
Usage: python3 scripts/phase6_p2_report.py [--dir result/phase6/p2] [--fig result/phase6/fig/main]
                                           [--speedup result/phase6/speedup.md]
"""
import argparse
import csv
import glob
import os
import re
import subprocess
from collections import defaultdict

import phase5_lib as L

KEYS = ["ssh", "bgl", "proteingym", "uniprot", "oas", "gg2", "sift", "gist"]
NAME = {"ssh": "SSH", "bgl": "BGL", "proteingym": "ProteinGym", "uniprot": "UniParc", "oas": "OAS",
        "gg2": "GG2", "sift": "SIFT", "gist": "GIST"}
STYLE = {  # label, color, marker
    "editann": ("EditANN", "#c0392b", "o"),
    "hnsw_pf": ("HNSW-PF", "#2471a3", "s"),
    "acorn_gamma": ("ACORN-γ", "#17a589", "^"),
    "acorn_1": ("ACORN-1", "#7d3c98", "v"),
    "pgvector_hnsw": ("pgvector", "#d35fb7", "h"),
    "cgk_lsh": ("CGK-LSH", "#d68910", "D"),
    "minhash_lsh": ("MinHash-LSH", "#7f8c8d", "P"),
    "ed_pre": ("ED-Pre", "#1c2833", "*"),
    "witness_scan": ("Witness-Scan", "#a04000", "X"),
}
CURVES = ("editann", "hnsw_pf", "acorn_gamma", "acorn_1", "pgvector_hnsw", "cgk_lsh", "minhash_lsh")
SINGLE = ("ed_pre", "witness_scan")
RECALLS = (0.90, 0.95, 0.99)


def cfg(key):
    out = subprocess.run(["bash", "-c", f". scripts/phase6_cfg.sh; cfg {key}; echo $CLS; echo $TAU"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return out[0].split(), int(out[1])


def method_of(r):
    m = r["method"]
    return "editann" if m.startswith("editann") else m


def load(d, key, cls, tau):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, f"{key}_test_{cls}_tau{tau}_*.csv"))):
        if not re.search(r"_(ea|pfx?|mh|cgk|acorn1?|pg)\.csv$", f):
            continue
        rows += L.read_rows(f)
    pts, lat, nq, inval = defaultdict(list), defaultdict(list), {}, 0
    for r in rows:
        if r["budget"] == "inf":
            continue
        m = method_of(r)
        pts[m].append((float(r["recall"]), float(r["qps"])))
        lat[m].append((float(r["recall"]), float(r["mean_ms"])))
        nq[m] = min(nq.get(m, 10 ** 9), int(r["queries"]))
        inval += int(r["invalid"])
    return pts, lat, nq, inval


def ea_budget_stats(d, key, cls, tau, r):
    """EditANN at the smallest budget whose recall >= r: (budget, mean latency of empty-F_Q queries, shortfall share)."""
    f = os.path.join(d, f"{key}_test_{cls}_tau{tau}_ea.csv")
    pq = os.path.join(d, "pq", f"{key}_test_{cls}_tau{tau}_ea.csv")
    if not os.path.exists(f) or not os.path.exists(pq):
        return None
    ok = [x for x in L.read_rows(f) if x["method"].startswith("editann") and x["budget"] != "inf"
          and float(x["recall"]) >= r]
    if not ok:
        return None
    row = min(ok, key=lambda x: float(x["budget"]))
    b = row["budget"]
    q = [x for x in L.read_rows(pq) if x["method"].startswith("editann") and x["budget"] == b]
    emp = [float(x["lat_ms"]) for x in q if x["empty_fq"] == "1"]
    sf = int(row["shortfall_queries"]) / max(1, int(row["queries"]))  # queries with fewer than k_Q legal answers
    return b, (sum(emp) / len(emp) if emp else None), sf, len(emp)


def frontier_lat(pts):
    fr = L.frontier([(r, 1.0 / ms) for r, ms in pts if ms > 0])
    return [(r, 1.0 / q) for r, q in fr]


def draw(panels, out, mode, xmin=0.6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 4
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.2 * rows), squeeze=False)
    handles = {}
    for i, (key, cls, tau, pts, lat, nq, _) in enumerate(panels):
        ax = axes[i // cols][i % cols]
        src = pts if mode == "qps" else lat
        xs = []
        for k in CURVES + SINGLE:
            if k not in src:
                continue
            label, color, marker = STYLE[k]
            if k in SINGLE:
                y = max(q for _, q in src[k]) if mode == "qps" else min(ms for _, ms in src[k])
                x = max(r for r, _ in src[k])
                h, = ax.plot([x], [y], marker=marker, ms=9, ls="", color=color, label=label)
                xs.append(x)
            else:
                fr = L.frontier(src[k]) if mode == "qps" else frontier_lat(src[k])
                fr = [p for p in fr if p[0] >= xmin]  # frontier over all points, drawn on [xmin, 1]
                if not fr:
                    continue
                h, = ax.plot([p[0] for p in fr], [p[1] for p in fr], marker=marker, ms=3.5,
                             lw=1.6 if k == "editann" else 1.1, color=color, label=label)
                xs += [p[0] for p in fr]
            handles[label] = h
        ax.set_title(NAME[key], fontsize=9)
        ax.set_xlim(xmin, 1.005)
        if mode == "latlog":
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3, which="both" if mode == "latlog" else "major")
        ax.tick_params(labelsize=7)
        if i % cols == 0:
            ax.set_ylabel("QPS (1 thread)" if mode == "qps" else "mean latency (ms)", fontsize=8)
        if i // cols == rows - 1:
            ax.set_xlabel("recall@10", fontsize=8)
    for j in range(len(panels), rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=len(handles), fontsize=8,
               frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="result/phase6/p2")
    ap.add_argument("--fig", default="result/phase6/fig/main")
    ap.add_argument("--speedup", default="result/phase6/speedup.md")
    ap.add_argument("--xmin", type=float, default=0.6, help="left end of the recall axis in the figures")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    panels, table = [], []
    for key in KEYS:
        classes, tau = cfg(key)
        for ci, cls in enumerate(classes):
            pts, lat, nq, inval = load(a.dir, key, cls, tau)
            if "editann" not in pts:
                continue
            if ci == 0:
                panels.append((key, cls, tau, pts, lat, nq, inval))
            table.append((key, cls, tau, ci == 0, pts, nq, inval))
    for mode in ("qps", "lat", "latlog"):
        draw(panels, f"{a.fig}_{mode}", mode, a.xmin)
    L_ = ["# Phase 6 P2: speed-up of EditANN at fixed recall (test queries)", "",
          f"Generated by `python3 scripts/phase6_p2_report.py --dir {a.dir} --fig {a.fig} --speedup {a.speedup}`.",
          "Speed-up = EditANN qps / baseline qps at the same recall@10 (Pareto frontiers, log-qps interpolation; "
          "single-thread queries, warmup 1 + 3 repetitions). n/r = EditANN or the baseline does not reach that "
          "recall; '-' = no run. Exact methods (ED-Pre, Witness-Scan) are compared at their own qps. "
          "main = the class shown in the main figure. 'q300' / 'q100' = that method ran on the first 300 / 100 test "
          "queries only (one run would exceed 3 hours; q100 = ACORN on gg2, where even 300 queries exceed it). empty-F_Q ms / shortfall = EditANN at the smallest budget reaching "
          "the recall: mean latency of the queries with no legal answer, and share of queries with shortfall.", ""]
    base_cols = ["hnsw_pf", "acorn_gamma", "acorn_1", "pgvector_hnsw", "cgk_lsh", "minhash_lsh", "ed_pre", "witness_scan"]
    L_ += ["| dataset | class | tau | main | recall | EditANN qps | " + " | ".join(STYLE[k][0] for k in base_cols)
           + " | EditANN B | empty-F_Q ms (n) | shortfall | invalid |",
           "|" + "---|" * (10 + len(base_cols))]
    for key, cls, tau, main, pts, nq, inval in table:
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
                note = f" (q{nq[k]})" if nq.get(k, 1000) < 1000 else ""
                cells.append("n/r" + note if ea is None or bq is None else f"{ea / bq:.2f}{note}")
            st = ea_budget_stats(a.dir, key, cls, tau, r)
            sb = "-" if not st else st[0]
            se = "-" if not st or st[1] is None else f"{st[1]:.3f} ({st[3]})"
            ss = "-" if not st else f"{st[2]:.3f}"
            L_.append(f"| {NAME[key]} | {cls} | {tau} | {'yes' if main else ''} | {r:.2f} | "
                      f"{'n/r' if ea is None else f'{ea:.0f}'} | " + " | ".join(cells) + f" | {sb} | {se} | {ss} | {inval} |")
    with open(a.speedup, "w") as f:
        f.write("\n".join(L_) + "\n")
    print(f"wrote {a.fig}_{{qps,lat,latlog}}.{{png,pdf}} ({len(panels)} panels), {a.speedup} ({len(table)} cells)")


if __name__ == "__main__":
    main()
