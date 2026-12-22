#!/usr/bin/env python3
"""Section 5.3 (query categories) and the tau effect (reads result files only).

Inputs (scripts/run/query_variation.sh; first 1000 test queries, warmup 1, 1 repetition; EditANN 1 thread,
HNSW-PF and ED-Pre 16 threads; main index of the dataset, whose T is the largest candidate tau):
  op   result/edit_ops/<key>_<set>_tau<t>.csv for the operation sets OPS of scripts/common/config.sh
       (op<ins|del|sub|mix>; SIFT: ophv<ins|del|sub|mix>) (+ pq/ per-query file); for SIFT the EditANN
       budgets 50000 and 100000 are in result/edit_ops_large/ (same name) and
       enter the summary only; the strata use the per-query files of result/edit_ops (budgets up to 20000)
  tau  result/tau/<key>_<cls>_tau<t>.csv (+ pq/); budgets 50000 / 100000, where run, in
       result/tau_large/ (same name, summary only, as for edit_ops_large)
  |F_Q| per query: result/fq_size/<key>_<query set>_tau<t>.csv (query,fq_size)
  |D_S| / n: the "|D_L|=.. |D_S|=.." line of the run manifest (.build.txt)
  tau reference: the main-comparison run at the selected tau, result/main/<key>_test_<cls>_tau<t>_{ea,pf}.csv
Per file: qps at recall 0.90 / 0.95 of EditANN and HNSW-PF (Pareto frontier, log-qps interpolation), ED-Pre's
qps (exact, recall 1), invalid answers. Strata (per-query files): EditANN at the smallest budget whose overall
recall reaches 0.95 (largest budget if none), HNSW-PF at the smallest K reaching 0.95 (largest if none), ED-Pre;
for every |F_Q| bin (0, 1-9, 10-99, 100-999, 1000-9999, >=10000) and every query-length quartile (code points
of the query string): number of queries, number with non-empty F_Q, mean recall over the queries with
non-empty F_Q (the per-query file writes recall 0 when F_Q is empty), mean latency (ms) over all queries.
Outputs: <out>.md, <out>_summary.csv, <out>_strata.csv
Usage: python3 scripts/report/query_variation.py --mode op|tau [--dir DIR] [--fq-dir DIR] [--out result/reports/edit_ops or result/reports/tau]
"""
import argparse
import csv
import os
import re
import subprocess
from collections import defaultdict

import curves as L

TAUS = {"ssh": [1, 2, 3], "uniprot": [2, 3, 5, 8, 10], "oas": [2, 4, 6, 8], "sift": [1, 2, 3]}
RECS = (0.90, 0.95)
FQ_BINS = [(0, 0, "0"), (1, 9, "1-9"), (10, 99, "10-99"), (100, 999, "100-999"), (1000, 9999, "1e3-1e4"),
           (10000, 1 << 62, ">=1e4")]


def cfg(key):
    out = subprocess.run(["bash", "-c", f". scripts/common/config.sh; cfg {key}; echo $D; echo $CLS; echo $TAU; echo $OPS"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return out[0], out[1].split(), int(out[2]), out[3].split()


def query_lengths(D, cls):
    v = f"dataset/{D}/vectors.fvecs"
    with open(v, "rb") as fv:
        dim = int.from_bytes(fv.read(4), "little")
    out = []
    with open(f"dataset/{D}/query_test_{cls}.txt", encoding="utf-8") as fq:
        for line in fq:
            tok = line.rstrip("\n").split(" ")
            out.append(len(" ".join(tok[:-dim])))
    return out


def summary(path):
    rows = L.read_rows(path)
    for d in ("edit_ops", "tau"):  # SIFT op / SIFT noise tau: EditANN budgets 50000 / 100000 (summary only)
        extra = path.replace(f"/{d}/", f"/{d}_large/")
        if extra != path and os.path.exists(extra):
            rows += L.read_rows(extra)
    res = {}
    for meth in ("editann", "hnsw_pf", "ed_pre"):
        rr = [r for r in rows if r["method"].startswith(meth) and r["budget"] != "inf"] if meth != "ed_pre" else \
            [r for r in rows if r["method"] == "ed_pre"]
        if not rr:
            continue
        inval = sum(int(r["invalid"]) for r in rr)
        if meth == "ed_pre":
            res[meth] = {"q": [float(rr[0]["qps"]) if float(rr[0]["recall"]) >= x else None for x in RECS],
                         "best": float(rr[0]["recall"]), "invalid": inval}
        else:
            fr = L.frontier([(float(r["recall"]), float(r["qps"])) for r in rr])
            res[meth] = {"q": [L.qps_at(fr, x) for x in RECS], "best": max(float(r["recall"]) for r in rr),
                         "invalid": inval}
        res[meth]["empty"] = int(rr[0]["empty_fq"])
    return res


def chosen_config(rows, meth):
    """budget value: smallest overall recall >= 0.95, else the largest."""
    rr = sorted(((float(r["budget"]), r) for r in rows if r["method"].startswith(meth) and r["budget"] not in ("inf", "-")),
                key=lambda x: x[0])
    if not rr:
        return None
    hit = [b for b, r in rr if float(r["recall"]) >= 0.95]
    b = hit[0] if hit else rr[-1][0]
    return next(r["budget"] for bb, r in rr if bb == b)


def strata(csv_path, pq_path, fq_path, qlen):
    rows = L.read_rows(csv_path)
    pick = {"editann": chosen_config(rows, "editann"), "hnsw_pf": chosen_config(rows, "hnsw_pf"), "ed_pre": "-"}
    fq = {}
    if os.path.exists(fq_path):
        for r in L.read_rows(fq_path):
            fq[int(r["query"])] = int(r["fq_size"])
    qs = sorted(qlen)
    quart = [qs[int(len(qs) * f)] for f in (0.25, 0.5, 0.75)] if qs else []

    def lbin(n):
        i = sum(n > x for x in quart)
        lo = [qs[0]] + [x + 1 for x in quart]
        hi = quart + [qs[-1]]
        return f"Q{i + 1} [{lo[i]},{hi[i]}]"

    acc = defaultdict(lambda: [0, 0, 0.0, 0.0])  # queries, queries with kq > 0, recall sum (kq > 0), latency sum
    with open(pq_path, newline="") as fp:
        for r in csv.DictReader(fp):
            meth = "editann" if r["method"].startswith("editann") else r["method"]
            if meth not in pick or pick[meth] is None or r["budget"] != pick[meth]:
                continue
            q = int(r["query"])
            keys = []
            if q in fq:
                f = fq[q]
                keys.append(("fq", next(lab for lo, hi, lab in FQ_BINS if lo <= f <= hi)))
            if q < len(qlen):
                keys.append(("len", lbin(qlen[q])))
            for k in keys:
                a = acc[(meth, pick[meth]) + k]
                a[0] += 1
                if int(r["kq"]) > 0:  # empty F_Q: no recall (per-query recall is written as 0)
                    a[1] += 1
                    a[2] += float(r["recall"])
                a[3] += float(r["lat_ms"])
    return pick, acc


def fq_share_short(manifest):
    if not os.path.exists(manifest):
        return None
    m = re.search(r"\|D_L\|=(\d+) \|D_S\|=(\d+)", open(manifest).read())
    return None if not m else int(m.group(2)) / (int(m.group(1)) + int(m.group(2)))


def f1(x, f="{:.1f}"):
    return "n/r" if x is None else f.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["op", "tau"], required=True)
    ap.add_argument("--dir", default=None, help="input directory (default <results>/edit_ops or <results>/tau)")
    ap.add_argument("--fq-dir", default="result/fq_size")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    name = "edit_ops" if a.mode == "op" else "tau"
    base = a.dir or f"{L.RESULTS}/" + name
    out = a.out or "result/reports/" + name
    shdr = ["dataset", "queries", "tau", "sel_tau", "empty_fq", "short_share"] + \
        [f"{m}_{x}" for m in ("editann", "hnsw_pf", "ed_pre") for x in ("best", "invalid", "qps@0.90", "qps@0.95")]
    md = [f"# {'Query categories (operation-specific noise queries)' if a.mode == 'op' else 'Effect of tau'}",
          "", f"Generated by `python3 scripts/report/query_variation.py --mode {a.mode} --out {out}`; inputs and "
          "definitions in the script docstring. First 1000 test queries, warmup 1, 1 repetition; EditANN single "
          "thread, HNSW-PF and ED-Pre 16 threads (as in the main comparison). "
          + ("HNSW-PF only at the selected tau. " if a.mode == "op" else
             "Rows marked main are the main-comparison runs at the selected tau (warmup 1, 3 repetitions). ")
          + "short_share = |D_S| / n (objects on the short-string path).", "",
          "## Summary", "", "| " + " | ".join(shdr) + " |", "|" + "---|" * len(shdr)]
    srows, strows, missing = [], [], []
    for key, taus in TAUS.items():
        D, classes, sel, ops = cfg(key)
        cl = ops if a.mode == "op" else classes
        for c in cl:
            qlen = query_lengths(D, c) if os.path.exists(f"dataset/{D}/query_test_{c}.txt") else []
            for t in taus:
                p = f"{base}/{key}_{c}_tau{t}.csv"
                if not os.path.exists(p):
                    missing.append(f"{key}/{c}/tau{t}")
                    continue
                s = summary(p)
                sh = fq_share_short(p + ".build.txt")
                row = [key, c, t, "yes" if t == sel else "", s.get("editann", {}).get("empty", ""),
                       f1(sh, "{:.4f}")]
                for m in ("editann", "hnsw_pf", "ed_pre"):
                    x = s.get(m)
                    row += ["-"] * 4 if x is None else [f"{x['best']:.4f}", x["invalid"], f1(x["q"][0]), f1(x["q"][1])]
                srows.append(row)
                md.append("| " + " | ".join(str(v) for v in row) + " |")
                pq = f"{base}/pq/{key}_{c}_tau{t}.csv"
                if not os.path.exists(pq):  # result/nonempty keeps no per-query files
                    pq = f"result/{name}/pq/{key}_{c}_tau{t}.csv"
                if os.path.exists(pq):
                    pick, acc = strata(p, pq, f"{a.fq_dir}/{key}_{c}_tau{t}.csv", qlen)
                    for (meth, cfgv, kind, b), (nq, nr, rs, ls) in sorted(acc.items()):
                        strows.append([key, c, t, meth, cfgv, kind, b, nq, nr, rs / nr if nr else None, ls / nq])
                if a.mode == "tau" and t == sel:
                    for part in ("ea", "eadn", "pf", "pfx", "pfdn"):  # every part of the main comparison
                        pp = f"{L.RESULTS}/main/{key}_test_{c}_tau{t}_{part}.csv"
                        if os.path.exists(pp):
                            s2 = summary(pp)
                            row = [key, c, t, "main", s2.get("editann", s2.get("hnsw_pf", {})).get("empty", ""), ""]
                            for m in ("editann", "hnsw_pf", "ed_pre"):
                                x = s2.get(m)
                                row += ["-"] * 4 if x is None else [f"{x['best']:.4f}", x["invalid"], f1(x["q"][0]),
                                                                    f1(x["q"][1])]
                            srows.append(row)
                            md.append("| " + " | ".join(str(v) for v in row) + " |")
    hh = ["dataset", "queries", "tau", "method", "config", "stratum", "bin", "queries", "queries_nonempty_fq",
          "mean_recall", "mean_lat_ms"]
    md += ["", "## Strata (EditANN / HNSW-PF at the smallest budget reaching overall recall 0.95; ED-Pre exact)", "",
           "| " + " | ".join(hh) + " |", "|" + "---|" * len(hh)]
    for r in strows:
        md.append("| " + " | ".join(str(x) for x in r[:9]) + f" | {f1(r[9], '{:.4f}')} | {r[10]:.3f} |")
    if missing:
        md += ["", "Missing: " + ", ".join(missing)]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".md", "w") as fo:
        fo.write("\n".join(md) + "\n")
    for suffix, h, rr in (("_summary.csv", shdr, srows), ("_strata.csv", hh, strows)):
        with open(out + suffix, "w", newline="") as fo:
            w = csv.writer(fo)
            w.writerow(h)
            w.writerows(rr)
    print(f"wrote {out}.md ({len(srows)} summary rows, {len(strows)} strata rows); missing {len(missing)}")


if __name__ == "__main__":
    main()
