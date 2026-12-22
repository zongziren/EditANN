#!/usr/bin/env python3
"""Section 5.5: index overhead of EditANN and every baseline (reads result files only).

Inputs (per dataset key, scripts/run/build_cost.sh; all builds with 32 threads):
  result/build_cost/<key>_<step>.csv, steps ea (fresh EditANN build + GE sidecar), eaq (EditANN queries,
  1 thread), base0 (exact scan only: data + EditANN index loaded), pf / pfq (HNSW-PF build / load + query),
  edpre, mh, cgkL<L>
  ACORN: result/acorn/<key>_val_<vcls>_tau<t>_<variant>_build.txt ("built seconds=.. vmhwm_kb=..") and
         the index file result/index/acorn/<D>_M32_<variant>.acorn_*; query VmHWM from the val CSV. Every built
         gamma is listed; the one used in the main comparison (ACG of scripts/common/config.sh) is marked.
  pgvector: result/pgvector/<key>_import.txt (index_build_seconds, table_bytes, index_bytes)
Definitions:
  index bytes (excl. raw) = structures without the raw vectors and strings (EditANN bytes_total, which includes
     the per-object witness occurrences read by the candidate test, + GE sidecar;
     baselines: method_bytes as reported by editann_bench). ACORN and pgvector store the vectors inside the
     index, so for them 'excl. raw' = file/relation size - n*dim*4 (derived; marked '~').
  incl. raw = excl. raw + raw vectors (n*dim*4) + raw strings (UTF-8 bytes of strings.txt without newlines).
  build VmHWM: EditANN = vmhwm_build_kb of the ea step (whole process: data + build);
     editann_bench baselines = vmhwm_kb of their step - vmhwm_kb of base0 (their process also holds the data
     and the EditANN index); ACORN = the build process (data + EditANN index + ACORN build).
  query VmHWM: EditANN = vmhwm_kb of eaq (data + index); HNSW-PF = pfq - base0; ACORN = val run - base0.
Outputs: <out>.md and <out>.csv
Usage: python3 scripts/report/build_cost.py [--dir result/build_cost] [--out result/reports/build_cost]
"""
import argparse
import csv
import glob
import os
import re
import subprocess

import curves as L

KEYS = ["ssh", "bgl", "proteingym", "uniprot", "oas", "gg2", "sift", "gist"]
GB = 1e9
KB_GB = 1024 / 1e9


def cfg(key):
    out = subprocess.run(["bash", "-c", f". scripts/common/config.sh; cfg {key}; echo $D; echo $VCLS; echo $TAU; "
                          "echo $CGKL; echo $ACG"], capture_output=True, text=True, check=True).stdout.split("\n")
    return out[0], out[1].split()[0], int(out[2]), out[3].split(), int(out[4])


def rows(path):
    return L.read_rows(path) if os.path.exists(path) else []


def raw_bytes(D):
    v = f"dataset/{D}/vectors.fvecs"
    s = f"dataset/{D}/strings.txt"
    with open(v, "rb") as fv:
        dim = int.from_bytes(fv.read(4), "little")
    n = os.path.getsize(v) // (4 + 4 * dim)
    with open(s, "rb") as fs:
        nl = sum(chunk.count(b"\n") for chunk in iter(lambda: fs.read(1 << 24), b""))
    return n, dim, n * dim * 4, os.path.getsize(s) - nl


def g(x, fmt="{:.2f}", pre=""):
    return "-" if x is None else pre + fmt.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="result/build_cost")
    ap.add_argument("--out", default="result/reports/build_cost")
    a = ap.parse_args()
    hdr = ["dataset", "method", "build_s", "build_vmhwm_gb", "query_vmhwm_gb", "bytes_excl_raw_gb",
           "bytes_incl_raw_gb", "note"]
    bhdr = ["dataset", "n", "dim", "dictionary", "memberships", "physical_edges", "edge_labels", "certificates",
            "short_buckets", "occurrences_flags", "ge_sidecar", "total_excl_raw", "raw_vectors", "raw_strings", "num_physical_edges",
            "num_label_incidences", "groups", "build_s", "ge_build_s"]
    out, brk, missing = [], [], []
    for key in KEYS:
        D, cls, tau, cgkl, acg = cfg(key)
        n, dim, rv, rs = raw_bytes(D)
        raw = rv + rs
        f = lambda s: os.path.join(a.dir, f"{key}_{s}.csv")  # noqa: E731
        base = rows(f("base0"))
        b0 = float(base[0]["vmhwm_kb"]) if base else None
        ea, eaq = rows(f("ea")), rows(f("eaq"))
        if ea:
            r = ea[0]
            ge = float(r["ge_bytes"])
            tot = float(r["bytes_total"]) + ge
            out.append([key, "EditANN", float(r["build_s"]) + float(r["ge_build_s"]),
                        float(r["vmhwm_build_kb"]) * KB_GB,
                        float(eaq[0]["vmhwm_kb"]) * KB_GB if eaq else None, tot / GB, (tot + raw) / GB,
                        "build_s includes the GE sidecar" if ge else ""])
            parts = [int(float(r[c])) for c in ("bytes_dictionary", "bytes_memberships", "bytes_edges",
                                                "bytes_labels", "bytes_certs", "bytes_short")]
            # the rest of bytes_total: per-object witness occurrences and the 1-byte long/short flag per object
            brk.append([key, n, dim] + parts + [int(float(r["bytes_total"])) - sum(parts)]
                       + [int(ge), int(tot), rv, rs, int(r["edges"]), int(r["label_incidences"]), int(r["groups"]),
                          float(r["build_s"]), float(r["ge_build_s"])])
        else:
            missing.append(f"{key}/ea")

        def delta(rr):
            return (float(rr[0]["vmhwm_kb"]) - b0) * KB_GB if rr and b0 is not None else None

        pf, pfq = rows(f("pf")), rows(f("pfq"))
        if pf:
            mb = float(pf[0]["method_bytes"])
            out.append([key, "HNSW-PF", float(pf[0]["method_build_s"]), delta(pf), delta(pfq), mb / GB,
                        (mb + raw) / GB, "M=16, efc=200; VmHWM = step - base0"])
        else:
            missing.append(f"{key}/pf")
        for step, name, note in (("edpre", "ED-Pre", "index for tau=%d" % tau),
                                 ("mh", "MinHash-LSH", "b_max=512, one index")):
            rr = rows(f(step))
            if rr:
                mb = max(float(x["method_bytes"]) for x in rr)
                bs = max(float(x["method_build_s"]) for x in rr)
                out.append([key, name, bs, delta(rr), None, mb / GB, (mb + raw) / GB, note + "; VmHWM = step - base0"])
            else:
                missing.append(f"{key}/{step}")
        for Lt in cgkl:
            rr = rows(f(f"cgkL{Lt}"))
            if rr:
                mbs = [float(x["method_bytes"]) for x in rr]
                bss = [float(x["method_build_s"]) for x in rr]
                out.append([key, f"CGK-LSH L={Lt}", max(bss), delta(rr), None, max(mbs) / GB, (max(mbs) + raw) / GB,
                            f"one index per m; largest m shown (smallest m: {min(bss):.1f} s, {min(mbs) / GB:.3f} GB);"
                            " L=0 = average length; VmHWM = step - base0"])
            else:
                missing.append(f"{key}/cgkL{Lt}")
        for v, name in (("one", "ACORN-1"), ("g12", "ACORN-γ12"), ("g80", "ACORN-γ80"), ("g256", "ACORN-γ256")):
            if v == f"g{acg}":
                name += " (main comparison)"
            bt = f"result/acorn/{key}_val_{cls}_tau{tau}_{v}_build.txt"
            m = re.search(r"built seconds=([\d.]+) vmhwm_kb=(\d+)", open(bt).read()) if os.path.exists(bt) else None
            if not m:
                continue
            idx = glob.glob(f"result/index/acorn/{D}_M32_{v}.acorn_*")
            fb = os.path.getsize(idx[0]) if idx else None
            vr = rows(f"result/acorn/{key}_val_{cls}_tau{tau}_{v}.csv")
            out.append([key, name, float(m.group(1)), int(m.group(2)) * KB_GB, delta(vr),
                        None if fb is None else (fb - rv) / GB, None if fb is None else (fb + rs) / GB,
                        "~excl. raw = index file - n*dim*4; build VmHWM = whole build process; query = val run - base0"])
        pg = f"result/pgvector/{key}_import.txt"
        if os.path.exists(pg):
            kv = dict(x.split("=", 1) for x in open(pg).read().split() if "=" in x)
            ib, tb = int(kv["index_bytes"]), int(kv["table_bytes"])
            out.append([key, "pgvector", float(kv["index_build_seconds"].replace(",", ".")), None, None,
                        (ib - rv) / GB, (ib + tb) / GB,
                        "HNSW m=16 efc=64, 31 parallel workers; ~excl. raw = index - n*dim*4; incl. raw = index + "
                        "table; memory is the server's (not per process)"])
        else:
            missing.append(f"{key}/pgvector")
    md = ["# Index overhead (all 8 datasets, EditANN and baselines)", "",
          f"Generated by `python3 scripts/report/build_cost.py --dir {a.dir} --out {a.out}`. Definitions are in "
          "the script docstring: 'excl. raw' leaves out the raw vectors and strings, 'incl. raw' adds them; build "
          "times are wall seconds with 32 threads (pgvector: 31 parallel maintenance workers); VmHWM of a baseline "
          "is its process VmHWM minus the base0 process (data + EditANN index + exact scan). '~' = derived by "
          "subtracting n*dim*4 from a size that stores the vectors.", "",
          "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in out:
        md.append(f"| {r[0]} | {r[1]} | {g(r[2], '{:.1f}')} | {g(r[3])} | {g(r[4])} | "
                  f"{g(r[5], '{:.3f}', '~' if r[1].startswith(('ACORN', 'pgvector')) else '')} | {g(r[6], '{:.3f}')} | "
                  f"{r[7]} |")
    md += ["", "## EditANN index bytes by part (fresh build, 32 threads)", "",
           "| " + " | ".join(bhdr) + " |", "|" + "---|" * len(bhdr)]
    for r in brk:
        md.append("| " + " | ".join(f"{x:.1f}" if isinstance(x, float) else str(x) for x in r) + " |")
    if missing:
        md += ["", "Missing: " + ", ".join(missing)]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".md", "w") as fo:
        fo.write("\n".join(md) + "\n")
    with open(a.out + ".csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(hdr)
        w.writerows(out)
    with open(a.out + "_editann_parts.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(bhdr)
        w.writerows(brk)
    print(f"wrote {a.out}.md / .csv / _editann_parts.csv ({len(out)} rows); missing {len(missing)}")


if __name__ == "__main__":
    main()
