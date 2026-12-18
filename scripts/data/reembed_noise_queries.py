#!/usr/bin/env python3
"""Re-embed the noise-class queries of a dataset whose vectors are computed from the strings.

scripts/data/make_queries.py (mode heldout_noise) gives a noise query the vector of its source
record v_x. For datasets whose vectors are an embedding of the string itself (ESM-2 for
proteins, DNABERT-2 for DNA) the query vector should instead be the embedding of the noisy
string. This script keeps every noise query string, source id and metadata row unchanged and
replaces only the vector, computed by the dataset's own DIR/embed.py (same model, pooling and
revision as the database vectors).

Inputs : DIR/query_<split>_noise.txt, DIR/source_ids_<split>_noise.txt, DIR/query_meta_<split>_noise.csv
Outputs: DIR/query_<split>_noise_reembed.txt, DIR/source_ids_<split>_noise_reembed.txt,
         DIR/query_meta_<split>_noise_reembed.csv   (the original files are not modified)
Work files (strings, fvecs, embed.py logs) go to --work.

Setup check: the first --check held-out strings are embedded in the same call; their vectors
must match DIR/heldout_vectors.fvecs (max abs difference printed; > --tol aborts), which
confirms that the embedding run reproduces the database embedding setup.

Usage: reembed_noise_queries.py --dataset DIR --python PY --work WORKDIR [--splits val,test]
           [--procs 4] [--threads 8] [--check 50] [--tol 1e-3]
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys


def read_fvecs(path):
    out = []
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                break
            d = struct.unpack("<i", h)[0]
            out.append(struct.unpack(f"<{d}f", f.read(4 * d)))
    return out


def read_fvec(path, idx):
    with open(path, "rb") as f:
        d = struct.unpack("<i", f.read(4))[0]
        f.seek(idx * 4 * (d + 1) + 4)
        return struct.unpack(f"<{d}f", f.read(4 * d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--python", required=True, help="interpreter with the embedding model's packages")
    ap.add_argument("--work", required=True)
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--check", type=int, default=50)
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    D = a.dataset
    os.makedirs(a.work, exist_ok=True)
    hstr = open(os.path.join(D, "heldout_strings.txt")).read().split("\n")[: a.check]
    splits = a.splits.split(",")
    qs = {}
    for s in splits:
        rows = open(os.path.join(D, f"query_{s}_noise.txt")).read().split("\n")
        qs[s] = [r.split(" ", 1)[0] for r in rows if r]
    # one embedding call for all strings: check strings first, then each split in order
    allstr = hstr + [x for s in splits for x in qs[s]]
    sin = os.path.join(a.work, "strings.txt")
    sout = os.path.join(a.work, "vectors.fvecs")
    with open(sin, "w") as f:
        f.write("\n".join(allstr) + "\n")
    cmd = [a.python, os.path.join(D, "embed.py"), "--in", sin, "--out", sout,
           "--procs", str(a.procs), "--threads", str(a.threads)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vecs = read_fvecs(sout)
    if len(vecs) != len(allstr):
        sys.exit(f"embedding count {len(vecs)} != {len(allstr)}")
    hv = os.path.join(D, "heldout_vectors.fvecs")
    md = max(abs(x - y) for i in range(len(hstr)) for x, y in zip(vecs[i], read_fvec(hv, i)))
    print(f"setup check: {len(hstr)} held-out strings, max |v_new - v_heldout| = {md:.3g}")
    if md > a.tol:
        sys.exit(f"setup check failed: {md} > {a.tol}")
    off = len(hstr)
    summary = {"dataset": D, "check_strings": len(hstr), "check_max_abs_diff": md,
               "embed": json.load(open(sout + ".json")), "splits": {}}
    for s in splits:
        vs = vecs[off: off + len(qs[s])]
        off += len(qs[s])
        q = os.path.join(D, f"query_{s}_noise_reembed.txt")
        with open(q, "w") as f:
            for st, v in zip(qs[s], vs):
                f.write(st + " " + " ".join(f"{x:.6f}" for x in v) + "\n")
        shutil.copyfile(os.path.join(D, f"source_ids_{s}_noise.txt"),
                        os.path.join(D, f"source_ids_{s}_noise_reembed.txt"))
        shutil.copyfile(os.path.join(D, f"query_meta_{s}_noise.csv"),
                        os.path.join(D, f"query_meta_{s}_noise_reembed.csv"))
        # how far the re-embedded vector moved from the source vector (cosine, normalized vectors)
        src = [int(x) for x in open(os.path.join(D, f"source_ids_{s}_noise.txt")).read().split()]
        cs = sorted(sum(x * y for x, y in zip(v, read_fvec(os.path.join(D, "vectors.fvecs"), i)))
                    for v, i in zip(vs, src))
        summary["splits"][s] = {"queries": len(vs), "cos_to_source_p10": cs[len(cs) // 10],
                                "cos_to_source_p50": cs[len(cs) // 2], "cos_to_source_min": cs[0]}
        print(f"{s}: {len(vs)} queries -> {q}; cos(new, source) min {cs[0]:.4f} "
              f"p10 {cs[len(cs) // 10]:.4f} p50 {cs[len(cs) // 2]:.4f}")
    json.dump(summary, open(os.path.join(a.work, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
