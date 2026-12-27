"""Recall-QPS curves shared by the reports (reads CSV files only).

Every method is a set of (recall, QPS) configuration points. Its curve is the Pareto frontier (higher
recall, higher QPS), and QPS(r) interpolates log(QPS) linearly in recall between consecutive frontier
points. A method reaches r if its best recall is at least r; below its lowest frontier recall, QPS(r) is
the QPS of that lowest point.
"""
import csv
import math
import os
import re

# Parts of scripts/run/main.sh that hold HNSW-PF rows; together they form one curve, the fastest setting at each recall
PF_PARTS = ("pf", "pfx", "pfdn", "pfv", "pfe", "pf1x")

# Timing results read by the reports: result/nonempty (QPS over the queries with nonempty F_Q, as in the
# paper; written by scripts/report/nonempty.py) or, with EDITANN_RESULTS=result, QPS over all queries.
RESULTS = os.environ.get("EDITANN_RESULTS", "result/nonempty")


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def method_of(row):
    """Curve of a row: every EditANN row belongs to 'editann' and every HNSW-PF row (efSearch settings and single
    round: hnsw_pf[_1r][_ef<c>][_efmin<f>]) to 'hnsw_pf'."""
    m = row["method"]
    if m.startswith("editann"):
        return "editann"
    return "hnsw_pf" if re.fullmatch(r"hnsw_pf(_1r)?(_ef\d+)?(_efmin\d+)?", m) else m


def query_set(key):
    """Test query set CLS of a dataset key (scripts/common/config.sh)."""
    import subprocess
    out = subprocess.run(["bash", "-c", f". scripts/common/config.sh; cfg {key}; echo $CLS"],
                         capture_output=True, text=True, check=True)
    return out.stdout.split()[0]


def read_rows_of(path, cls):
    """Rows of a timing CSV that must come from the test query set cls (every tag \"<key>_test_<cls>_tau..\").
    The file names of the k, ablation and sweep results do not name the query set, so a file left by a run on
    another query set stops the report instead of being reported under cls."""
    rows = read_rows(path)
    bad = sorted({r["tag"] for r in rows if f"_test_{cls}_tau" not in r["tag"]})
    if bad:
        raise SystemExit(f"{path}: rows of another query set (e.g. tag {bad[0]}); expected query set {cls}. "
                         "Move the file away and rerun its job.")
    return rows


def frontier(pts):
    """Pareto frontier of (recall, qps) points, sorted by recall."""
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
