"""Shared helpers for the phase-5 summaries and the main figure (reads CSVs only).

Curves: every method is a set of (recall, qps) configuration points. Its curve is the Pareto
frontier (higher recall, higher qps), and QPS(r) is the linear interpolation of log(qps) in
recall between consecutive frontier points. A method "reaches" r if its best recall >= r; for r
below its lowest frontier recall, QPS(r) is the qps of that lowest point (it delivers more than
r). For EditANN the part of the decision interval below its lowest recall is reported as
uncovered.

Ratios:
  R_approx = min over r in [lo, 0.95] (step 0.005) of QPS_EditANN(r) / max over approximate
             baselines reaching r of QPS_b(r); baselines that cannot reach r do not take part.
  R_exact  = QPS_EditANN(0.95) / max(QPS_ED-Pre, QPS_Witness-Scan).
"""
import csv
import math

APPROX = ("hnsw_pf", "cgk_lsh", "minhash_lsh", "acorn_1", "acorn_gamma")
EXACT = ("ed_pre", "witness_scan")


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def series_key(r):
    """Curve identity of a CSV row: EditANN variants are split by entry_k (S)."""
    m = r["method"]
    if m.startswith("editann_ge") or m.startswith("editann_ln_ge"):  # incl. _cp / _cs variants
        return f"{m}:{r['entry_k']}"
    # --label rows (final configuration "editann", ablation labels): entry_k holds S (0 = portal)
    if m.startswith("editann") and r.get("entry_k", "-") not in ("-", ""):
        return f"{m}:{r['entry_k']}"
    return m


def points(rows):
    out = {}
    for r in rows:
        if r["budget"] == "inf":
            continue
        out.setdefault(series_key(r), []).append((float(r["recall"]), float(r["qps"])))
    return out


def frontier(pts):
    pts = sorted(pts, key=lambda p: (-p[0], -p[1]))
    out, best = [], -1.0
    for r, q in pts:
        if q > best:
            out.append((r, q))
            best = q
    return sorted(out)


def qps_at(fr, r):
    """fr: frontier sorted by recall. None if r is not reached."""
    if not fr or fr[-1][0] < r - 1e-12:
        return None
    if r <= fr[0][0]:
        return fr[0][1]
    for (r0, q0), (r1, q1) in zip(fr, fr[1:]):
        if r0 <= r <= r1:
            if r1 == r0:
                return max(q0, q1)
            w = (r - r0) / (r1 - r0)
            return math.exp((1 - w) * math.log(q0) + w * math.log(q1))
    return fr[-1][1]


def grid(lo, hi=0.95, step=0.005):
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 6) for i in range(n + 1)]


def r_approx(ea_fr, base_frs, lo, hi=0.95, use_uncovered=False):
    """Returns (R or None, argmin r, winner baseline at argmin, uncovered (lo, r_min) or None).
    use_uncovered: also use r below EditANN's lowest recall (QPS = that of its lowest point)."""
    best = None
    unc = None
    if ea_fr and ea_fr[0][0] > lo + 1e-12:
        unc = (lo, min(ea_fr[0][0], hi))
    for r in grid(lo, hi):
        q = qps_at(ea_fr, r)
        if q is None:
            return (0.0, r, "EditANN does not reach r", unc)
        if unc and r < ea_fr[0][0] and not use_uncovered:
            continue  # uncovered part: reported, not used
        bq = [(qps_at(f, r), name) for name, f in base_frs.items()]
        bq = [x for x in bq if x[0] is not None]
        if not bq:
            continue
        b, name = max(bq)
        ratio = q / b
        if best is None or ratio < best[0]:
            best = (ratio, r, name)
    if best is None:
        return (None, None, None, unc)
    return (*best, unc)


def r_exact(ea_fr, exact_pts):
    q = qps_at(ea_fr, 0.95)
    ex = [max(p[1] for p in pts) for name, pts in exact_pts.items() if pts]
    if q is None or not ex:
        return None
    return q / max(ex)
