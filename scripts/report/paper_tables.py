#!/usr/bin/env python3
"""LaTeX tables, the tau figure and a fact sheet for Section 5 of the paper (reads result files only).

Inputs (produced by the scripts in scripts/run/ and scripts/report/):
  result/main/<key>_test_<cls>_tau<t>_<part>.csv          main comparison (scripts/report/main.py inputs)
  result/main/<key>_test_<cls>_tau<t>_ea.csv.build.txt    final index manifest (|D_L|, |D_S|)
  result/reports/build_cost.csv, result/build_cost/<key>_ea.build.txt
                                                          index overhead (+ occurrence arrays of the count filter)
  result/reports/ablation.csv, ablation_layout.csv        ablations
  result/reports/breakdown.csv                            query-time shares (detailed-timing pass)
  result/reports/tau_summary.csv, edit_ops_summary.csv    tau study and edit-operation classes
  result/reports/k.csv, result/k/<key>_k<k>.csv           k in {10, 50, 100}
  dataset/<dir>/strings.txt                              string-length quantiles (code points, nearest rank)
Outputs (in --out, default result/paper):
  tab_datasets.tex, tab_speedup.tex (selected class), tab_speedup_other.tex (second class), tab_overhead.tex,
  tab_ablation.tex, tab_breakdown.tex, tab_k.tex, tab_work.tex, fig_tau.pdf / .png, facts.md (every range quoted in the text)
Usage: python3 scripts/report/paper_tables.py [--out result/paper]
"""
import argparse
import csv
import glob
import math
import os
import re

import curves as L
import main as P

KEYS = P.KEYS
NAME = P.NAME
CLSNAME = {"noise": "noise", "heldout": "held-out", "noise_reembed": "noise, re-emb.",
           "heldout_string": "held-out str."}
DOMAIN = {"ssh": "system log", "bgl": "system log", "proteingym": "protein (DMS)", "uniprot": "protein",
          "oas": "antibody DNA", "gg2": "16S rRNA", "sift": "re-paired", "gist": "re-paired"}
ALPHA = {"ssh": "text", "bgl": "text", "proteingym": "amino acids", "uniprot": "amino acids", "oas": "ACGT",
         "gg2": "ACGT", "sift": "text", "gist": "text"}
VEC = {"ssh": "MiniLM (context)", "bgl": "MiniLM (context)", "proteingym": "ESM-2", "uniprot": "MiniLM (annot.)",
       "oas": "DNABERT-2", "gg2": "DNABERT-2", "sift": "SIFT1M", "gist": "GIST1M"}
BASE = [("hnsw_pf", "HNSW-PF"), ("pgvector_hnsw", "pgvector"), ("cgk_lsh", "CGK-LSH"),
        ("minhash_lsh", "MinHash-LSH"), ("ed_pre", "ED-Pre"), ("witness_scan", "Witness-Scan")]
ACORN = ("acorn_1", "acorn_gamma")
RECS = (0.90, 0.95)


def cfg_all(key):
    import subprocess
    out = subprocess.run(["bash", "-c", f". scripts/common/config.sh; cfg {key}; echo $CLS; echo $TAU; echo $T; "
                          "echo $ELL; echo $R; echo $S; echo $D"], capture_output=True, text=True, check=True)
    v = out.stdout.split("\n")
    return {"cls": v[0].split(), "tau": int(v[1]), "T": int(v[2]), "ell": int(v[3]), "R": int(v[4]),
            "S": int(v[5]), "dir": v[6]}


def fit_width(tex):
    """Scale the tabular of a table* down to the text width when it is wider."""
    if "\\begin{table*}" not in tex:
        return tex
    tex = tex.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}", 1)
    return tex.replace("\\end{tabular}", "\\end{tabular}}", 1)


def fnum(x, d=2):
    return "n/r" if x is None else f"{x:.{d}f}"


def fx(x):
    """Speed-up ratio: 3 significant digits."""
    if x is None:
        return "n/r"
    return f"{x:.2f}" if x < 10 else (f"{x:.1f}" if x < 100 else f"{x:.0f}")


def quantile(sorted_vals, p):
    i = max(0, min(len(sorted_vals) - 1, math.ceil(p * len(sorted_vals)) - 1))
    return sorted_vals[i]


def string_lengths(d):
    path = f"dataset/{d}/strings.txt"
    with open(path, encoding="utf-8") as f:
        ls = sorted(len(line.rstrip("\n")) for line in f)
    return {p: quantile(ls, p) for p in (0.1, 0.5, 0.9)} | {"max": ls[-1], "n": len(ls)}


def manifest_split(path):
    t = open(path).read()
    m = re.search(r"\|D_L\|=(\d+) \|D_S\|=(\d+)", t)
    return int(m.group(1)), int(m.group(2))


def cell(key, cls, tau):
    """Speed-ups of EditANN over every baseline at RECS, as in scripts/report/main.py."""
    pts, _, nq, inval = P.load("result/main", key, cls, tau)
    fr = {k: L.frontier(v) for k, v in pts.items()}
    out = {"invalid": inval, "nq": nq, "best": {k: max(r for r, _ in v) for k, v in pts.items()}}
    for r in RECS + (0.99,):
        ea = L.qps_at(fr["editann"], r)
        out[("ea", r)] = ea
        for k in [b for b, _ in BASE] + list(ACORN):
            if k not in pts:
                out[(k, r)] = "-"
                continue
            if k in P.SINGLE:
                rec = max(x for x, _ in pts[k])
                bq = max(q for _, q in pts[k]) if rec >= r - 1e-12 else None
            else:
                bq = L.qps_at(fr[k], r)
            out[(k, r)] = None if ea is None or bq is None else ea / bq
    return out


def work_rows(key, cls, tau, d="result/main"):
    """All rows of the main-comparison files of one cell (same file set as main.load)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(d, f"{key}_test_{cls}_tau{tau}_*.csv"))):
        if re.search(r"_(ea|pfx?|mh|cgk|acorn1?|pg)\.csv$", f):
            rows += L.read_rows(f)
    return rows


def fastest_at(rows, method, r):
    """Setting of `method` reaching recall r (None if none): EditANN at its smallest budget (as in the
    breakdown of Section 5.4), a baseline at its highest-QPS setting (its parameters need not be ordered)."""
    ok = [x for x in rows if P.method_of(x) == method and x["budget"] != "inf" and float(x["recall"]) >= r]
    if not ok:
        return None
    if method == "editann":
        return min(ok, key=lambda x: float(x["budget"]))
    return max(ok, key=lambda x: float(x["qps"]))


def tests(row):
    """Exact threshold tests per query: long-object DPs plus short-string DPs."""
    return float(row["ed_calls"]) + float(row["short_ed_calls"])


def fk(x):
    """Per-query count: integer below 1000, otherwise 3 significant digits with a k suffix."""
    if x < 999.5:
        return f"{x:.0f}"
    return f"{x / 1000:.2f}k" if x < 9995 else (f"{x / 1000:.1f}k" if x < 99950 else f"{x / 1000:.0f}k")


def speedup_table(rows, caption, label):
    head = " & ".join(n for _, n in BASE)
    L_ = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular}{@{}ll r" + "r" * len(BASE) + " r" + "r" * len(BASE) + "@{}}", r"\toprule",
          r"& & \multicolumn{" + str(len(BASE) + 1) + r"}{c}{recall@10 $=0.90$} & \multicolumn{" + str(len(BASE) + 1)
          + r"}{c}{recall@10 $=0.95$}\\",
          r"\cmidrule(lr){3-" + str(3 + len(BASE)) + r"}\cmidrule(l){" + str(4 + len(BASE)) + "-" + str(4 + 2 * len(BASE)) + "}",
          r"Dataset & $\tau$ & QPS & " + head + r" & QPS & " + head + r"\\", r"\midrule"]
    for key, cls, tau, c in rows:
        vals = []
        for r in RECS:
            vals.append(fnum(c[("ea", r)], 0) if c[("ea", r)] is not None else "n/r")
            for k, _ in BASE:
                v = c[(k, r)]
                s = "--" if v == "-" else fx(v)
                q = c["nq"].get(k, 1000)
                if q < 1000 and s not in ("--",):
                    s += r"$^{\dagger}$"
                vals.append(s)
        L_.append(f"{NAME[key]} & {tau} & " + " & ".join(vals) + r"\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\caption{" + caption + "}", r"\label{" + label + "}", r"\end{table*}"]
    return fit_width("\n".join(L_) + "\n")



def text_overlaps(fig):
    """Pairs of drawn text labels (tick labels inside the view, titles, axis labels, legend) whose boxes intersect."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    texts = []
    for ax in fig.axes:
        for axis, (v0, v1) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(v0, v1), max(v0, v1)
            for tick in axis.get_major_ticks():
                if lo <= tick.get_loc() <= hi and tick.label1.get_visible():
                    texts.append(tick.label1)
        texts += [ax.title, ax.xaxis.label, ax.yaxis.label]
    for leg in fig.legends:
        texts += leg.get_texts()
    seen, items = set(), []
    for t in texts:
        if id(t) in seen or not t.get_visible() or not str(t.get_text()).strip():
            continue
        seen.add(id(t))
        items.append((t.get_text(), t.get_window_extent(rend)))
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            bi, bj = items[i][1], items[j][1]
            if bi.x0 < bj.x1 and bj.x0 < bi.x1 and bi.y0 < bj.y1 and bj.y0 < bi.y1:
                bad.append((items[i][0], items[j][0]))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="result/paper")
    ap.add_argument("--skip-lengths", action="store_true", help="do not read strings.txt (lengths shown as -)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C = {k: cfg_all(k) for k in KEYS}
    facts = ["# Facts for Section 5 (generated by scripts/report/paper_tables.py; every range below is computed here)", ""]

    # ---------- datasets ----------
    t = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}llrrlrrr@{}}", r"\toprule",
         r"Dataset & Domain & $n$ & $D$ & Vector & $\tau$ & $T$ & $\ell$\\", r"\midrule"]
    dfacts = []
    for k in KEYS:
        c = C[k]
        dl, ds = manifest_split(f"result/main/{k}_test_{c['cls'][0]}_tau{c['tau']}_ea.csv.build.txt")
        n = dl + ds
        dim = {"ssh": 384, "bgl": 384, "proteingym": 480, "uniprot": 384, "oas": 768, "gg2": 768, "sift": 128,
               "gist": 960}[k]
        t.append(f"{NAME[k]} & {DOMAIN[k]} & {n:,} & {dim} & {VEC[k]} & {c['tau']} & {c['T']} & {c['ell']}\\\\")
        lens = "-" if a.skip_lengths else "/".join(str(v) for v in [string_lengths(c["dir"])[p] for p in (0.1, 0.5, 0.9)])
        dfacts.append(f"- {NAME[k]}: tau {c['tau']}, T {c['T']}, ell {c['ell']}, R_seed {c['R']}, S {c['S']}, "
                      f"short share {100 * ds / n:.2f}%, |s| p10/p50/p90 {lens}")
    t += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Datasets ($n$: number of objects; $D$: vector dimension; $\tau$: default edit threshold; "
          r"$T$, $\ell$: index parameters).}", r"\label{tab:datasets}", r"\end{table}"]
    open(f"{a.out}/tab_datasets.tex", "w").write("\n".join(t).replace("{,}", ",") + "\n")
    facts += ["## Datasets and configuration"] + dfacts + [""]

    # ---------- speed-up ----------
    cells = {}
    for k in KEYS:
        for cls in C[k]["cls"]:
            cells[(k, cls)] = cell(k, cls, C[k]["tau"])
    main_rows = [(k, C[k]["cls"][0], C[k]["tau"], cells[(k, C[k]["cls"][0])]) for k in KEYS]
    other_rows = [(k, C[k]["cls"][1], C[k]["tau"], cells[(k, C[k]["cls"][1])]) for k in KEYS]
    cap = (r"Speed-up of \editann{} at fixed recall@10 on test queries: \editann{}'s QPS (one thread) and the ratio "
           r"of its QPS to each baseline's QPS at the same recall. n/r: the baseline does not reach the recall. "
           r"$^{\dagger}$: the baseline ran on the first 300 test queries. ACORN-1 and ACORN-$\gamma$ reach "
           r"recall at most 0.80 and are omitted.")
    open(f"{a.out}/tab_speedup.tex", "w").write(
        speedup_table(main_rows, cap + " $\\tau$ as in Table~\\ref{tab:datasets}.", "tab:speedup"))
    open(f"{a.out}/tab_speedup_other.tex", "w").write(
        speedup_table(other_rows, cap + " Second query class of each dataset.", "tab:speedup-other"))

    inval = sum(c["invalid"] for c in cells.values())
    facts += [f"- invalid answers over all main-comparison rows (16 cells, all methods and budgets): {inval}"]
    acorn_best = max((c["best"].get(m, 0), k, cls, m) for (k, cls), c in cells.items() for m in ACORN)
    facts += [f"- ACORN best test recall over all cells: {acorn_best[0]:.4f} ({acorn_best[3]}, {acorn_best[1]} {acorn_best[2]})"]
    for which, rows in (("selected class", main_rows), ("second class", other_rows)):
        for r in RECS + (0.99,):
            for m, name in BASE:
                vals = [(c[(m, r)], k) for k, _, _, c in rows if c[(m, r)] not in ("-",)]
                got = [(v, k) for v, k in vals if v is not None]
                nr = [k for v, k in vals if v is None]
                if got:
                    lo, hi = min(got), max(got)
                    below = [f"{NAME[k]} {v:.2f}" for v, k in got if v < 1]
                    facts.append(f"- {which}, recall {r:.2f}, vs {name}: {len(got)} cells with a ratio, "
                                 f"{lo[0]:.2f}x ({NAME[lo[1]]}) to {hi[0]:.2f}x ({NAME[hi[1]]}); n/r: "
                                 f"{', '.join(NAME[k] for k in nr) or 'none'}; ratio < 1: {', '.join(below) or 'none'}")
            ea = [(c[('ea', r)], k) for k, _, _, c in rows]
            facts.append(f"- {which}, recall {r:.2f}, EditANN QPS: "
                         + ", ".join(f"{NAME[k]} {'n/r' if v is None else f'{v:.0f}'}" for v, k in ea))
    # empty feasible sets and shortfall at the smallest EditANN budget reaching the recall
    for which, rows in (("selected class", main_rows), ("second class", other_rows)):
        for r in RECS:
            parts = []
            for k, cls, tau_, _ in rows:
                st = P.ea_budget_stats("result/main", k, cls, tau_, r)
                if st:
                    em = "-" if st[1] is None else f"{st[1]:.2f} ms"
                    parts.append(f"{NAME[k]} B={st[0]} empty={st[3]} ({em}) shortfall={st[2]:.3f}")
            facts.append(f"- {which}, recall {r:.2f}, EditANN at the smallest budget: " + "; ".join(parts))
    # best recall per baseline per cell, HNSW-PF and pgvector
    for m in ("hnsw_pf", "pgvector_hnsw", "editann"):
        facts.append(f"- best test recall of {m}: " + ", ".join(
            f"{NAME[k]}/{cls} {c['best'].get(m, float('nan')):.4f}" for (k, cls), c in cells.items()))

    # ---------- work per query (counters of the main-comparison runs) ----------
    WM = [("hnsw_pf", "HNSW-PF"), ("ed_pre", "ED-Pre"), ("witness_scan", "Witness-Scan"),
          ("minhash_lsh", "MinHash"), ("cgk_lsh", "CGK")]
    t = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{@{}l" + "r" * (2 + len(WM)) + "@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{\editann{}} & \multicolumn{" + str(len(WM)) + r"}{c}{Threshold tests}\\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-" + str(3 + len(WM)) + "}",
         "Dataset & Exp. & Tests & " + " & ".join(n for _, n in WM) + r"\\", r"\midrule"]
    wfacts = []
    for k in KEYS:
        rows = work_rows(k, C[k]["cls"][0], C[k]["tau"])
        ea = fastest_at(rows, "editann", 0.95)
        cells_ = [fk(float(ea["expanded"])), fk(tests(ea))]
        for m, _ in WM:
            r = fastest_at(rows, m, 0.95)
            s = "n/r" if r is None else fk(tests(r)) + (r"$^{\dagger}$" if int(r["queries"]) < 1000 else "")
            cells_.append(s)
        t.append(f"{NAME[k]} & " + " & ".join(cells_) + r"\\")
        wfacts.append(f"- {NAME[k]} @0.95: EditANN B={ea['budget']} recall {float(ea['recall']):.3f} expanded "
                      f"{float(ea['expanded']):.1f} tests {tests(ea):.1f} (short {float(ea['short_ed_calls']):.1f}); "
                      + "; ".join(f"{n} " + ("n/r" if (r := fastest_at(rows, m, 0.95)) is None else
                                             f"{tests(r):.1f} (setting {r['budget']}, recall {float(r['recall']):.3f}, "
                                             f"{r['queries']} queries)") for m, n in WM))
    t += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Work per query at recall@10 0.95 (\editann{}: smallest budget reaching it; baselines: fastest "
          r"setting reaching it): objects expanded by \editann{} and exact threshold tests on long and short strings. "
          r"n/r: recall not reached; "
          r"$^{\dagger}$: first 300 test queries.}",
          r"\label{tab:work}", r"\end{table}"]
    open(f"{a.out}/tab_work.tex", "w").write("\n".join(t) + "\n")
    facts += ["", "## Work per query at recall 0.95 (EditANN: smallest budget, baselines: fastest setting reaching it; tests = ed_calls + short_ed_calls)"]
    facts += wfacts
    for m, n in WM:
        rat = []
        for k in KEYS:
            rows = work_rows(k, C[k]["cls"][0], C[k]["tau"])
            r = fastest_at(rows, m, 0.95)
            if r is not None:
                rat.append((tests(r) / tests(fastest_at(rows, "editann", 0.95)), NAME[k]))
        facts.append(f"- {n} tests / EditANN tests: " + ", ".join(f"{k} {x:.2f}" for x, k in rat)
                     + f"; min {min(rat)[0]:.2f} ({min(rat)[1]}), max {max(rat)[0]:.2f} ({max(rat)[1]})")
    for r_ in RECS:
        sp = []
        for k, _, _, c in main_rows:
            v = c[("hnsw_pf", r_)]
            sp.append(f"{NAME[k]} " + ("n/r" if v is None else f"{v:.2f}"))
        facts.append(f"- speed-up over HNSW-PF per dataset at {r_:.2f}: " + ", ".join(sp))
    facts += ["", "## Work per query versus k at recall@k 0.90 (same selection rule)"]
    for k in ("bgl", "uniprot", "gg2"):
        c = C[k]
        parts, ends = [], {}
        for kk in (10, 50, 100):
            rows = (work_rows(k, c["cls"][0], c["tau"]) if kk == 10
                    else [dict(r) for r in L.read_rows(f"result/k/{k}_k{kk}.csv")])
            rows = [r for r in rows if r["k"] == str(kk)]
            ea, pf = fastest_at(rows, "editann", 0.90), fastest_at(rows, "hnsw_pf", 0.90)
            parts.append(f"k={kk}: EditANN tests {tests(ea):.0f} (B={ea['budget']}), HNSW-PF tests "
                         + ("n/r" if pf is None else f"{tests(pf):.0f} (K_max={pf['budget']})"))
            ends[kk] = (tests(ea), None if pf is None else tests(pf))
        grow = f"growth k=10 to 100: EditANN {ends[100][0] / ends[10][0]:.2f}x"
        if ends[10][1] and ends[100][1]:
            grow += f", HNSW-PF {ends[100][1] / ends[10][1]:.2f}x"
        facts.append(f"- {NAME[k]}: " + "; ".join(parts) + "; " + grow)

    # ---------- index overhead ----------
    cost = L.read_rows("result/reports/build_cost.csv")
    gsel = {"ssh": "256", "bgl": "256", "gg2": "256", "gist": "256"}
    cols = [("EditANN", "EditANN"), ("HNSW-PF", "HNSW-PF"), ("ED-Pre", "ED-Pre"), ("MinHash-LSH", "MinHash"),
            ("CGK-LSH", "CGK"), ("ACORN-1", "ACORN-1"), ("ACORN-γ", r"ACORN-$\gamma$"), ("pgvector", "pgvector")]

    def cost_get(k, m, field):
        if m == "CGK-LSH":  # both truncation lengths are part of the CGK-LSH frontier
            rs = [r for r in cost if r["dataset"] == k and r["method"].startswith("CGK-LSH")]
            return sum(float(r[field]) for r in rs) if rs else None
        name = f"ACORN-γ{gsel.get(k, '80')}" if m == "ACORN-γ" else m
        rs = [r for r in cost if r["dataset"] == k and r["method"] == name]
        return float(rs[0][field]) if rs and rs[0][field] not in ("", "-") else None

    aux = {}
    for k in KEYS:
        m_ = re.search(r"aux_occurrences=(\d+)", open(f"result/build_cost/{k}_ea.build.txt").read())
        aux[k] = int(m_.group(1))
    t = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}l" + "r" * len(cols) + "r" * len(cols) + "@{}}", r"\toprule",
         r"& \multicolumn{" + str(len(cols)) + r"}{c}{Build time (s, 32 threads)} & \multicolumn{" + str(len(cols))
         + r"}{c}{Index size excluding raw vectors and strings (GB)}\\",
         r"\cmidrule(lr){2-" + str(1 + len(cols)) + r"}\cmidrule(l){" + str(2 + len(cols)) + "-" + str(1 + 2 * len(cols)) + "}",
         "Dataset & " + " & ".join(n for _, n in cols) + " & " + " & ".join(n for _, n in cols) + r"\\", r"\midrule"]
    ov_facts = []
    for k in KEYS:
        b = [cost_get(k, m, "build_s") for m, _ in cols]
        g = [cost_get(k, m, "bytes_excl_raw_gb") for m, _ in cols]
        g[0] = g[0] + aux[k] / 1e9  # EditANN: + per-object occurrence arrays read by the count filter
        bs = ["--" if x is None else (f"{x:.0f}" if x >= 1 else "$<$1") for x in b]
        gs = ["--" if x is None else f"{x:.2f}" for x in g]
        for i in (5, 6, 7):  # ACORN and pgvector: index file minus n*d*4
            if gs[i] != "--":
                gs[i] = "$\\approx$" + gs[i]
        t.append(f"{NAME[k]} & " + " & ".join(bs) + " & " + " & ".join(gs) + r"\\")
        man = open(f"result/build_cost/{k}_ea.build.txt").read()
        mb = re.search(r"build_seconds: (.*)", man)
        st = dict(re.findall(r"(\w+)=([\d.]+)", mb.group(1))) if mb else {}
        comp = re.search(r"components=([\d.]+) \(in optimize\)", man)
        share = (f"optimize share {100 * float(st['optimize']) / float(st['total']):.1f}%, components / optimize "
                 f"{100 * float(comp.group(1)) / float(st['optimize']):.1f}%") if st and comp else ""
        ov_facts.append(f"- {NAME[k]} EditANN build stages (s): {mb.group(1) if mb else '-'}; {share}; "
                        f"MinHash-LSH index / EditANN index = {g[3] / g[0]:.2f}; EditANN / ACORN-gamma = {g[0] / g[6]:.3f}")
        ov_facts.append(f"- {NAME[k]}: EditANN build {b[0]:.0f} s, index {g[0]:.3f} GB (incl. occurrence arrays "
                        f"{aux[k] / 1e9:.3f} GB); HNSW-PF build {b[1]:.0f} s; ACORN-gamma build {b[6]:.0f} s; "
                        f"MinHash {g[3]:.2f} GB")
    t += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Index construction. \editann{}'s time and size include the global-entry HNSW where it is used "
          r"(SSH, BGL, SIFT, GIST) and the per-object witness occurrences read by the count filter. "
          r"ACORN-$\gamma$ uses the $\gamma$ of the test runs (256 on SSH, BGL, GG2, GIST; 80 otherwise). "
          r"CGK-LSH includes both truncation lengths. $\approx$: index file size minus $4nD$ bytes.}",
          r"\label{tab:overhead}", r"\end{table*}"]
    open(f"{a.out}/tab_overhead.tex", "w").write(fit_width("\n".join(t) + "\n"))
    facts += ["", "## Index overhead"] + ov_facts

    # ---------- ablation ----------
    abl = L.read_rows("result/reports/ablation.csv")
    AK = ["ssh", "uniprot", "oas", "sift"]
    VAR = [("fixed", "Fixed-position witnesses"), ("random", "Random disjoint witnesses"),
           ("g0", r"$\lambda_g=0$"), ("b0", r"$\lambda_b=0$"), ("f0", r"$\lambda_f=0$"), ("c0", r"$\lambda_c=0$"),
           ("skel", r"Backbone only ($R=0$)"), ("nocert", "No certificates")]
    t = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{@{}l" + "rr" * len(AK) + "@{}}", r"\toprule",
         "& " + " & ".join(r"\multicolumn{2}{c}{" + NAME[k] + "}" for k in AK) + r"\\",
         "".join(r"\cmidrule(lr){" + f"{2 + 2 * i}-{3 + 2 * i}" + "}" for i in range(len(AK))),
         "Variant & " + " & ".join(["0.90 & 0.95"] * len(AK)) + r"\\", r"\midrule"]
    for v, desc in VAR:
        vals = []
        for k in AK:
            rr = [r for r in abl if r["dataset"] == k and r["variant"] == v]
            if not rr:
                vals += ["--", "--"]
                continue
            r = rr[0]
            same = v == "orig" and C[k]["R"] == 0 and C[k]["S"] == 0
            for col in ("x_main@0.90", "x_main@0.95"):
                vals.append("(=)" if same else ("n/r" if r[col] in ("", "n/r") else f"{float(r[col]):.2f}"))
        t.append(desc + " & " + " & ".join(vals) + r"\\")
    t += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Ablations: QPS relative to the final configuration at recall@10 0.90 and 0.95 "
          r"(n/r: recall not reached).}",
          r"\label{tab:ablation}", r"\end{table}"]
    open(f"{a.out}/tab_ablation.tex", "w").write("\n".join(t) + "\n")
    lay = L.read_rows("result/reports/ablation_layout.csv")
    facts += ["", "## Ablation"]
    for v, desc in VAR:
        xs = [(float(r["x_main@0.90"]), r["dataset"]) for r in abl if r["variant"] == v and r["x_main@0.90"] not in ("", "n/r")]
        if xs:
            facts.append(f"- {v}: x_main@0.90 " + ", ".join(f"{k} {x:.2f}" for x, k in xs))
    sw = L.read_rows("result/reports/sweep.csv")
    for k in AK:
        p1 = [r for r in sw if r["dataset"] == k and r["variant"] == "p1"]
        ea = cost_get(k, "EditANN", "build_s")
        if p1 and ea:
            facts.append(f"- one pass {k}: build {float(p1[0]['build_s']):.1f} s vs ten passes (build-cost run) {ea:.1f} s = "
                         f"{ea / float(p1[0]['build_s']):.2f}x faster; x_main@0.90 {float(p1[0]['x_main@0.90']):.2f}")
    for k in AK:
        sh = [r for r in lay if r["dataset"] == k]
        d = {r["layout"]: r for r in sh}
        facts.append(f"- layout {k}: shared {float(d['shared']['bytes']) / 1e9:.3f} GB qps@0.90 "
                     f"{float(d['shared']['qps@0.90']):.1f}; per-group {float(d['pergroup']['bytes']) / 1e9:.3f} GB "
                     f"qps@0.90 {float(d['pergroup']['qps@0.90']):.1f}")

    # ---------- breakdown ----------
    brk = L.read_rows("result/reports/breakdown.csv")
    t = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r"Dataset & $B$ & Act. & Score & Adj. & Pred. & Expanded & Adj. scanned & ED calls\\", r"\midrule"]
    for k in KEYS:
        cls = C[k]["cls"][0]
        rr = [r for r in brk if r["dataset"] == k and r["class"] == cls and r["point"] == "r>=0.95"]
        if not rr:
            continue
        r = rr[0]
        act = sum(float(r[c]) for c in ("% keys", "% portal+seed", "% ge", "% act score"))
        facts.append(f"- breakdown {NAME[k]} ({cls}, B={r['budget']}): expanded {float(r['expanded']):.1f}, ED calls "
                     f"{float(r['ED calls']):.1f}, decided without a DP {100 * (1 - float(r['ED calls']) / float(r['expanded'])):.1f}%")
        t.append(f"{NAME[k]} & {r['budget']} & {act:.0f} & {float(r['% score+queue']):.0f} & "
                 f"{float(r['% adjacency']):.0f} & {float(r['% predicate']):.0f} & {float(r['expanded']):.0f} & "
                 f"{float(r['adj scanned']):.0f} & {float(r['ED calls']):.0f}\\\\")
    t += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Share of search time (\%) per stage at the smallest budget $B$ reaching recall@10 0.95 "
          r"(query class of Table~\ref{tab:datasets}): activation (substring lookup, portals, seeds and their scoring), vector scoring and "
          r"queue operations, adjacency scans with label tests, and predicate checks (threshold DP and "
          r"Equation~\eqref{eq:propagation}). The last three columns are means per query.}",
          r"\label{tab:breakdown}", r"\end{table}"]
    open(f"{a.out}/tab_breakdown.tex", "w").write("\n".join(t) + "\n")

    # ---------- k ----------
    ks = L.read_rows("result/reports/k.csv")
    t = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{@{}l" + "rrr" * 3 + "@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{\editann{} QPS} & \multicolumn{3}{c}{$\times$ HNSW-PF} & \multicolumn{3}{c}{$\times$ ED-Pre}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
         r"Dataset & 10 & 50 & 100 & 10 & 50 & 100 & 10 & 50 & 100\\", r"\midrule"]
    for k in KEYS:
        rr = {int(r["k"]): r for r in ks if r["dataset"] == k}
        if not rr:
            continue
        q = [rr[x]["editann_qps@0.90"] for x in (10, 50, 100)]
        hp = [rr[x]["x_pf@0.90"] for x in (10, 50, 100)]
        ep = [rr[x]["x_edpre@0.90"] for x in (10, 50, 100)]
        f = lambda s, d=2: s if s in ("n/r", "-", "") else (fx(float(s)) if d == 2 else f"{float(s):.0f}")
        t.append(f"{NAME[k]} & " + " & ".join(f(x, 0) for x in q) + " & " + " & ".join(f(x) for x in hp) + " & "
                 + " & ".join(f(x) for x in ep) + r"\\")
    t += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Effect of $k$ at recall@$k$ 0.90 (default $\tau$). "
          r"$\times$: \editann{}'s QPS over the baseline's QPS at the same recall.}",
          r"\label{tab:k}", r"\end{table}"]
    open(f"{a.out}/tab_k.tex", "w").write("\n".join(t) + "\n")

    # ---------- tau figure ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    # text set by LaTeX with the paper's font (acmart: Libertine), embedded as Type 1
    plt.rcParams.update({"text.usetex": True, "font.family": "serif",
                         "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}"
                                                r"\usepackage[libertine]{newtxmath}"})
    TEXLAB = {"ACORN-γ": r"ACORN-$\gamma$"}
    tau = [r for r in L.read_rows("result/reports/tau_summary.csv") if r["sel_tau"] != "main"]
    TK = ["ssh", "uniprot", "oas", "sift"]
    TR = "0.90"  # recall target of the tau figure
    fig, axs = plt.subplots(1, 4, figsize=(3.35, 1.3))
    for ax, k in zip(axs, TK):
        cls = C[k]["cls"][0]
        rr = sorted([r for r in tau if r["dataset"] == k and r["class"] == cls], key=lambda r: int(r["tau"]))
        for col, m in ((f"editann_qps@{TR}", "editann"), (f"hnsw_pf_qps@{TR}", "hnsw_pf"), (f"ed_pre_qps@{TR}", "ed_pre")):
            xs = [int(r["tau"]) for r in rr if r[col] not in ("n/r", "-", "")]
            ys = [float(r[col]) for r in rr if r[col] not in ("n/r", "-", "")]
            lab, color, mk = P.STYLE[m]
            lab = TEXLAB.get(lab, lab)
            if xs:
                ax.plot(xs, ys, marker=mk, color=color, label=lab, ms=2.6, lw=1.0)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0,) if hi / lo > 100 else (1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(NAME[k], fontsize=6.5, pad=1.5)
        ax.set_xticks([int(r["tau"]) for r in rr])
        ax.tick_params(labelsize=5.5, pad=1, length=2)
        ax.set_xlabel(r"$\tau$", fontsize=6.5, labelpad=0)
    axs[0].set_ylabel("QPS", fontsize=6.5, labelpad=1)
    h, l_ = axs[1].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=6.5, frameon=False,
               handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.86), pad=0.15, w_pad=0.25)
    bad = text_overlaps(fig)
    if bad:
        raise SystemExit("fig_tau: overlapping labels: " + "; ".join(f"{x!r} / {y!r}" for x, y in bad))
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}/fig_tau.{ext}", dpi=200)
    facts += ["", f"## tau study (figure: QPS at {TR}, selected class; lines per recall target)"]
    for k in TK:
        cls = C[k]["cls"][0]
        rr = sorted([r for r in tau if r["dataset"] == k and r["class"] == cls], key=lambda r: int(r["tau"]))
        for t in ("0.90", "0.95"):
            facts.append(f"- {k}/{cls} @{t}: " + "; ".join(
                f"tau {r['tau']}: EA {r[f'editann_qps@{t}']} PF {r[f'hnsw_pf_qps@{t}']} ED {r[f'ed_pre_qps@{t}']}" for r in rr))
            ea = [float(r[f"editann_qps@{t}"]) for r in rr if r[f"editann_qps@{t}"] not in ("n/r", "-", "")]
            ed = [float(r[f"ed_pre_qps@{t}"]) for r in rr if r[f"ed_pre_qps@{t}"] not in ("n/r", "-", "")]
            vs_pf = [f"tau {r['tau']} {float(r[f'editann_qps@{t}']) / float(r[f'hnsw_pf_qps@{t}']):.2f}x" for r in rr
                     if r[f"hnsw_pf_qps@{t}"] not in ("n/r", "-", "") and r[f"editann_qps@{t}"] not in ("n/r", "-", "")]
            vs_ed = [f"tau {r['tau']} {float(r[f'editann_qps@{t}']) / float(r[f'ed_pre_qps@{t}']):.2f}x" for r in rr
                     if r[f"ed_pre_qps@{t}"] not in ("n/r", "-", "") and r[f"editann_qps@{t}"] not in ("n/r", "-", "")]
            facts.append(f"  - @{t}: EditANN max/min over tau {max(ea) / min(ea):.2f}; ED-Pre first/last tau "
                         f"{ed[0] / ed[-1]:.1f}; EA/PF: {', '.join(vs_pf) or 'none'}; EA/ED: {', '.join(vs_ed)}")


    # ---------- main figure at paper size ----------
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.35))
    handles = {}
    for i, k in enumerate(KEYS):
        ax = axes[i // 4][i % 4]
        _, lat, _, _ = P.load("result/main", k, C[k]["cls"][0], C[k]["tau"])
        for m in P.CURVES + P.SINGLE:
            if m not in lat:
                continue
            lab, colr, mk = P.STYLE[m]
            lab = TEXLAB.get(lab, lab)
            if m in P.SINGLE:
                h, = ax.plot([max(r for r, _ in lat[m])], [min(ms for _, ms in lat[m])], marker=mk, ms=5.5, ls="",
                             color=colr, label=lab)
            else:
                fr = [q for q in P.frontier_lat(lat[m]) if q[0] >= 0.6]
                # display only: omit a point when a higher-recall point of the same method is at most 5% slower
                fr = [q for q in fr if not any(o[0] > q[0] and o[1] <= 1.05 * q[1] for o in fr)]
                # display only: GIST pgvector point ef_search 40 x max_scan_tuples 30000 (recall 0.742, 27.0 ms)
                # lies above the line between its neighbours; it is left out of the drawn curve
                if (k, m) == ("gist", "pgvector_hnsw"):
                    fr = [q for q in fr if not (abs(q[0] - 0.742060) < 1e-6)]
                if not fr:
                    continue
                h, = ax.plot([q[0] for q in fr], [q[1] for q in fr], marker=mk, ms=2.4,
                             lw=1.3 if m == "editann" else 0.9, color=colr, label=lab)
            handles[lab] = h
        ax.set_title(NAME[k], fontsize=8, pad=2)
        ax.set_xlim(0.6, 1.005)
        ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        subs = (1.0,) if hi / lo > 100 else (1.0, 2.0, 5.0)
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(labelsize=6.5, pad=1.5)
        if i % 4 == 0:
            ax.set_ylabel("Latency (ms)", fontsize=7.5)
        if i // 4 == 1:
            ax.set_xlabel("Recall@10", fontsize=7.5)
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=len(handles), fontsize=6.8,
               frameon=False, handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}/fig_main.{ext}", dpi=200)

    # ---------- breakdown and overhead figure ----------
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(7.0, 2.15))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.25, 1.25], wspace=0.45, left=0.095, right=0.995, top=0.79, bottom=0.27)
    ax = fig.add_subplot(gs[0])
    STG = [("Activation", ("% keys", "% portal+seed", "% ge", "% act score"), "#66c2a5"),
           ("Scoring + queue", ("% score+queue",), "#8da0cb"),
           ("Adjacency", ("% adjacency",), "#e5c494"),
           ("Predicate", ("% predicate",), "#fc8d62")]
    names = []
    for i, k in enumerate(KEYS):
        cls = C[k]["cls"][0]
        rr = [r for r in brk if r["dataset"] == k and r["class"] == cls and r["point"] == "r>=0.95"]
        r = rr[0]
        left = 0.0
        for j, (lab, cols_, colr) in enumerate(STG):
            v = sum(float(r[c]) for c in cols_)
            ax.barh(i, v, left=left, color=colr, edgecolor="white", lw=0.4, height=0.72, label=lab if i == 0 else None)
            if v >= 9:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6)
            left += v
        names.append(NAME[k])
    ax.set_yticks(range(len(KEYS)))
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(r"Share of search time (\%)", fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.5, frameon=False,
              handlelength=1.0, columnspacing=0.8)
    MS = [("EditANN", "editann"), ("HNSW-PF", "hnsw_pf"), ("ED-Pre", "ed_pre"), ("MinHash-LSH", "minhash_lsh"),
          ("CGK-LSH", "cgk_lsh"), ("ACORN-1", "acorn_1"), ("ACORN-γ", "acorn_gamma"), ("pgvector", "pgvector_hnsw")]
    w = 0.86 / len(MS)
    for pi, (field, ylab) in enumerate((("build_s", "Build time (s)"), ("bytes_excl_raw_gb", "Index size (GB)"))):
        ax = fig.add_subplot(gs[pi + 1])
        for j, (m, sk) in enumerate(MS):
            ys = []
            for k in KEYS:
                v = cost_get(k, m, field)
                if field == "bytes_excl_raw_gb" and m == "EditANN":
                    v = v + aux[k] / 1e9
                ys.append(v if v else float("nan"))
            xs = [i - 0.43 + w * (j + 0.5) for i in range(len(KEYS))]
            lab, colr, _ = P.STYLE[sk]
            lab = TEXLAB.get(lab, lab)
            ax.bar(xs, ys, width=w, color=colr, edgecolor="none", label=lab if pi == 0 else None)
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylabel(ylab, fontsize=7)
        ax.set_xticks(range(len(KEYS)))
        ax.set_xticklabels([NAME[k] for k in KEYS], rotation=35, ha="right", fontsize=6.5)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlim(-0.55, len(KEYS) - 0.45)
        if pi == 0:
            ax.legend(loc="lower center", bbox_to_anchor=(1.12, 1.0), ncol=4, fontsize=6.5, frameon=False,
                      handlelength=1.0, columnspacing=0.8)
    for x, txt in ((0.215, "(a) Query-time breakdown"), (0.545, "(b) Build time"), (0.865, "(c) Index size")):
        fig.text(x, 0.015, txt, ha="center", fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}/fig_breakdown_overhead.{ext}", dpi=200)

    # ---------- edit-operation classes ----------
    ops = [r for r in L.read_rows("result/reports/edit_ops_summary.csv") if r["sel_tau"] == "yes"]
    facts += ["", "## edit-operation classes at the selected tau (QPS at 0.90)"]
    for k in TK:
        rr = [r for r in ops if r["dataset"] == k]
        facts.append(f"- {k}: " + "; ".join(
            f"{r['class']} EA {r['editann_qps@0.90']} PF {r['hnsw_pf_qps@0.90']} (best {r['hnsw_pf_best']}) "
            f"ED {r['ed_pre_qps@0.90']}" for r in rr))
    open(f"{a.out}/facts.md", "w").write("\n".join(facts) + "\n")
    print(f"wrote {a.out}/tab_*.tex, fig_tau.pdf, facts.md; invalid = {inval}")


if __name__ == "__main__":
    main()
