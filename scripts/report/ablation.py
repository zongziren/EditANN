#!/usr/bin/env python3
"""Section 5.6: ablations at equal recall, fixed-parameter and equal-memory views (reads result files only).

Inputs: result/ablation/<key>_<variant>.csv (scripts/run/ablation.sh time / layout; first 1000 test
queries, warmup 1, 1 repetition, 1 thread), the layout manifests <key>_layout_pergroup.csv
.build.txt (line "edge_layout=pergroup ... total_excl_raw_pergroup=..").
For every variant: index bytes (excl. raw vectors and strings; main_plus_ge_bytes = EditANN structures + global-entry
sidecar when the method uses it), groups / physical edges / label incidences, and qps at recall 0.90 / 0.95 (Pareto
frontier over the budget grid, log-qps interpolation; budgets are tuned per variant to reach the same recall).
  fixed-parameter view: qps ratio variant / main (same T, ell, knn, alpha, passes; R = 20 unless the variant is
                        about R).
  equal-memory view:    qps ratio variant / R family at the variant's bytes. The R family is skel (R = 0), R5,
                        R10, main (R = 20), R40, all with the final query configuration; its qps at a given recall
                        is interpolated linearly in bytes (log qps). 'out' = the variant's bytes lie outside the
                        family's range.
Search options: one option toggled relative to the final configuration (scripts/run/ablation.sh time):
plain / cf / start / cf_start name the options a variant uses (cf = candidate-first order with preloading,
start = additional start vertices); only the variants that differ from the final configuration in one option exist.
Datasets: KEYS for the ablations, LAYOUT_KEYS for the edge layout.
Layout: shared physical edges (main index) vs per-group lists derived from it (same binary, same configuration);
bytes of the per-group layout = total_excl_raw_pergroup (+ the global-entry sidecar when used).
Outputs: <out>.md and <out>.csv
Usage: python3 scripts/report/ablation.py [--dir result/ablation] [--out result/reports/ablation]
"""
import argparse
import csv
import math
import os
import re

import curves as L

KEYS = ["bgl", "uniprot", "oas", "sift", "ssh", "proteingym", "gg2", "gist"]  # ablations (Table 4: the first four)
LAYOUT_KEYS = ["uniprot", "oas"]  # shared vs per-group edges (Section 5.5)
RECS = (0.90, 0.95)
DESC = {
    "main": "final configuration (reference)",
    "g0": "without the compatible-sharing reward (lambda_g = 0)",
    "b0": "without the incompatible-sharing penalty (lambda_b = 0)",
    "f0": "without the group-load term (lambda_f = 0)",
    "c0": "without the connectivity-repair term (lambda_c = 0)",
    "fixed": "fixed-position witnesses (no optimization)",
    "random": "random disjoint witnesses (no optimization)",
    "freq": "lowest-frequency witnesses, the initialization of Algorithm 1 (no optimization)",
    "skel": "backbone only (R = 0)",
    "R5": "navigation degree R = 5", "R10": "navigation degree R = 10", "R40": "navigation degree R = 40",
    "nocert": "certificates off (--use-certs 0)",
    "gfb": "no graph: Witness-Sort's candidates in navigation order, the best B verified",
    "plain": "neither candidate-first order nor additional start vertices",
    "cf": "candidate-first order with preloading, no additional start vertices",
    "start": "additional start vertices, no candidate-first order",
    "cf_start": "candidate-first order with preloading and additional start vertices",
}
ORDER = ["main", "g0", "b0", "f0", "c0", "fixed", "random", "freq", "skel", "R5", "R10", "R40", "nocert", "gfb", "plain", "cf",
         "start", "cf_start"]
SEARCH = ["plain", "cf", "start", "cf_start"]  # run only when one option differs from the final configuration
FAMILY = ["skel", "R5", "R10", "main", "R40"]


def load(path, cls):
    if not os.path.exists(path):
        return None
    rows = [r for r in L.read_rows_of(path, cls) if (r["method"].startswith("editann") or r["method"] == "witness_sort_budget")
            and r["budget"] != "inf"]
    if not rows:
        return None
    inval = sum(int(r["invalid"]) for r in rows)
    fr = L.frontier([(float(r["recall"]), float(r["qps"])) for r in rows])
    r0 = rows[0]
    return {"bytes": float(r0["main_plus_ge_bytes"]), "groups": int(r0["groups"]), "edges": int(r0["edges"]),
            "labels": int(r0["label_incidences"]), "q": [L.qps_at(fr, x) for x in RECS], "invalid": inval,
            "best": max(float(r["recall"]) for r in rows), "ge": float(r0["ge_bytes"])}


def interp_family(fam, i, b):
    pts = sorted((v["bytes"], v["q"][i]) for v in fam if v["q"][i] is not None)
    if len(pts) < 2 or not pts[0][0] <= b <= pts[-1][0]:
        return None
    for (b0, q0), (b1, q1) in zip(pts, pts[1:]):
        if b0 <= b <= b1:
            if b1 == b0:
                return max(q0, q1)
            w = (b - b0) / (b1 - b0)
            return math.exp((1 - w) * math.log(q0) + w * math.log(q1))
    return None


def fmt(x, f="{:.1f}"):
    return "n/r" if x is None else f.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=f"{L.RESULTS}/ablation")
    ap.add_argument("--out", default="result/reports/ablation")
    a = ap.parse_args()
    hdr = ["dataset", "variant", "description", "bytes_gb", "groups", "physical_edges", "label_incidences",
           "best_recall", "invalid"] + [f"qps@{r:.2f}" for r in RECS] + [f"x_main@{r:.2f}" for r in RECS] \
        + [f"x_mem@{r:.2f}" for r in RECS]
    md = ["# Ablations (equal recall; fixed-parameter and equal-memory views)", "",
          f"Generated by `python3 scripts/report/ablation.py --dir {a.dir} --out {a.out}`; definitions in the "
          "script docstring. Representative datasets, selected tau, first 1000 test queries, warmup 1, "
          "1 repetition, 1 thread. x_main = qps / qps(main) at the same recall (fixed graph parameters); "
          "x_mem = qps / qps of the R family (skel, R5, R10, main, R40) interpolated at the variant's bytes "
          "(equal total memory; 'out' = outside the family's range). n/r = recall not reached.", "",
          "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    out, lay, missing = [], [], []
    for key in KEYS:
        cls = L.query_set(key)
        V = {v: load(os.path.join(a.dir, f"{key}_{v}.csv"), cls) for v in ORDER}
        missing += [f"{key}/{v}" for v in ORDER if V[v] is None and v not in SEARCH]
        fam = [V[v] for v in FAMILY if V[v] is not None]
        m = V["main"]
        for v in ORDER:
            x = V[v]
            if x is None:
                continue
            xm = [None if (m is None or q is None or m["q"][i] is None) else q / m["q"][i] for i, q in enumerate(x["q"])]
            xe = []
            for i, q in enumerate(x["q"]):
                f = interp_family(fam, i, x["bytes"])
                xe.append("out" if f is None and q is not None else (None if q is None else q / f))
            row = [key, v, DESC[v], x["bytes"] / 1e9, x["groups"], x["edges"], x["labels"], x["best"], x["invalid"]] \
                + x["q"] + xm + xe
            out.append(row)
            md.append(f"| {key} | {v} | {DESC[v]} | {x['bytes'] / 1e9:.3f} | {x['groups']} | {x['edges']} | "
                      f"{x['labels']} | {x['best']:.4f} | {x['invalid']} | "
                      + " | ".join(fmt(q) for q in x["q"]) + " | "
                      + " | ".join(fmt(q, "{:.2f}") for q in xm) + " | "
                      + " | ".join(q if isinstance(q, str) else fmt(q, "{:.2f}") for q in xe) + " |")
    for key in LAYOUT_KEYS:
        for l in ("shared", "pergroup"):
            p = os.path.join(a.dir, f"{key}_layout_{l}.csv")
            x = load(p, L.query_set(key))
            if x is None:
                missing.append(f"{key}/layout_{l}")
                continue
            b = x["bytes"]
            if l == "pergroup":
                mm = re.search(r"total_excl_raw_pergroup=(\d+)", open(p + ".build.txt").read()) \
                    if os.path.exists(p + ".build.txt") else None
                b = float(mm.group(1)) + x["ge"] if mm else None
            lay.append([key, l, b, x["best"], x["invalid"]] + x["q"])
    md += ["", "## Shared physical edges vs per-group edge lists (main index, same binary)", "",
           "| dataset | layout | bytes_gb | best_recall | invalid | " + " | ".join(f"qps@{r:.2f}" for r in RECS)
           + " | " + " | ".join(f"pergroup/shared@{r:.2f}" for r in RECS) + " |", "|" + "---|" * (5 + 2 * len(RECS))]
    for r in lay:
        sh = next((s for s in lay if s[0] == r[0] and s[1] == "shared"), None)
        ratio = [None if (r[1] != "pergroup" or sh is None or q is None or sh[5 + i] is None) else q / sh[5 + i]
                 for i, q in enumerate(r[5:])]
        md.append(f"| {r[0]} | {r[1]} | {fmt(r[2] and r[2] / 1e9, '{:.3f}')} | {r[3]:.4f} | {r[4]} | "
                  + " | ".join(fmt(q) for q in r[5:]) + " | "
                  + " | ".join("" if r[1] == "shared" else fmt(q, "{:.2f}") for q in ratio) + " |")
    if missing:
        md += ["", "Missing: " + ", ".join(missing)]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".md", "w") as fo:
        fo.write("\n".join(md) + "\n")
    with open(a.out + ".csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(hdr)
        w.writerows(out)
    with open(a.out + "_layout.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["dataset", "layout", "bytes", "best_recall", "invalid"] + [f"qps@{r:.2f}" for r in RECS])
        w.writerows(lay)
    print(f"wrote {a.out}.md / .csv / _layout.csv ({len(out)} variant rows, {len(lay)} layout rows); "
          f"missing {len(missing)}")


if __name__ == "__main__":
    main()
