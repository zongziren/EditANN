#!/usr/bin/env python3
"""Test queries of SIFT and GIST: a held-out string with an official query vector (query set heldout_vector).

Query i keeps the string of query i of the query set heldout_string (a held-out BGL message,
heldout_strings.txt[heldout_index], scripts/data/make_queries.py) and takes vector i of a query fvecs file whose
vectors are not in the database (the official SIFT1M / GIST1M query vectors, sift_query.fvecs / gist_query.fvecs).
Neither part comes from a database object, so the source id is -1 and no object is excluded.

Usage:
  scripts/data/make_heldout_vector_queries.py --dataset DIR --vectors Q.fvecs [--split test]
      [--from-class heldout_string] [--class heldout_vector]
Outputs DIR/query_<split>_<class>.txt, DIR/source_ids_<split>_<class>.txt, DIR/query_meta_<split>_<class>.csv
(columns as in scripts/data/make_queries.py; heldout_index = the held-out string, record_id = the row of
Q.fvecs). Existing outputs are never overwritten. Standard library only.
"""
import argparse
import csv
import os
import struct
import sys


def read_strings(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [line.rstrip("\n") for line in f]


def fvecs(path):
    out = []
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                break
            d = struct.unpack("<i", h)[0]
            out.append(struct.unpack(f"<{d}f", f.read(4 * d)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--vectors", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--from-class", default="heldout_string")
    p.add_argument("--class", dest="cls", default="heldout_vector")
    a = p.parse_args()
    ds = a.dataset
    outs = [os.path.join(ds, f"{pre}_{a.split}_{a.cls}.{ext}") for pre, ext in
            (("query", "txt"), ("source_ids", "txt"), ("query_meta", "csv"))]
    for o in outs:
        if os.path.exists(o):
            sys.exit(f"exists: {o}")
    with open(os.path.join(ds, "vectors.fvecs"), "rb") as f:
        dim = struct.unpack("<i", f.read(4))[0]
    hstr = read_strings(os.path.join(ds, "heldout_strings.txt"))
    meta = list(csv.DictReader(open(os.path.join(ds, f"query_meta_{a.split}_{a.from_class}.csv"))))
    base_q = read_strings(os.path.join(ds, f"query_{a.split}_{a.from_class}.txt"))
    qv = fvecs(a.vectors)
    if len(qv) < len(meta):
        sys.exit(f"{a.vectors} holds {len(qv)} vectors, need {len(meta)}")
    if any(len(v) != dim for v in qv):
        sys.exit(f"{a.vectors}: dimension differs from the database ({dim})")
    with open(outs[0], "w", encoding="utf-8") as qf, open(outs[1], "w") as sf, open(outs[2], "w") as mf:
        mf.write("class,query,source_id,heldout_index,record_id,injected_edits,ops,true_ed,len\n")
        for i, m in enumerate(meta):
            s = hstr[int(m["heldout_index"])]
            # the query line of the base set is "<string> <f1> ... <f_dim>": its string must be the held-out string
            if " ".join(base_q[i].split(" ")[:-dim]) != s:
                sys.exit(f"query {i}: string differs from heldout_strings.txt[{m['heldout_index']}]")
            qf.write(s + " " + " ".join(f"{v:.6f}" for v in qv[i]) + "\n")
            sf.write("-1\n")
            mf.write(f"{a.cls},{i},-1,{m['heldout_index']},{i},0,,-1,{len(s)}\n")
    print(f"{len(meta)} {a.cls} queries (strings of {a.from_class}, vectors 0..{len(meta) - 1} of {a.vectors})")


if __name__ == "__main__":
    main()
