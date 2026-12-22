#!/usr/bin/env python3
"""Section 5.3 on SIFT: edit-operation query sets with the official query vectors (query sets ophv<type>).

The test queries of SIFT pair a held-out string with an official query vector (query set heldout_vector,
scripts/data/make_heldout_vector_queries.py). For the edit-operation study, the query strings and excluded
source ids of the operation sets op<type> (scripts/data/make_op_queries.py) are kept, and query i takes the
vector of line i of query_test_heldout_vector.txt instead of the source object's vector.
Writes query_test_ophv<type>.txt and source_ids_test_ophv<type>.txt (existing files are never overwritten).
Usage: python3 scripts/data/make_ophv_queries.py --dataset dataset/<dir>
"""
import argparse
import os
import shutil
import struct
import sys


def lines(path):
    with open(path, encoding="utf-8", newline="\n") as f:
        return [line.rstrip("\n") for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    with open(f"{a.dataset}/vectors.fvecs", "rb") as f:
        dim = struct.unpack("<i", f.read(4))[0]
    hv = [ln.split(" ")[-dim:] for ln in lines(f"{a.dataset}/query_test_heldout_vector.txt")]
    for t in ("ins", "del", "sub", "mix"):
        out = f"{a.dataset}/query_test_ophv{t}.txt"
        if os.path.exists(out):
            sys.exit(f"refusing to overwrite {out}")
        q = lines(f"{a.dataset}/query_test_op{t}.txt")
        if len(q) > len(hv):
            sys.exit(f"{len(q)} operation queries but {len(hv)} official query vectors")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            for i, ln in enumerate(q):
                f.write(" ".join(ln.split(" ")[:-dim] + hv[i]) + "\n")
        shutil.copyfile(f"{a.dataset}/source_ids_test_op{t}.txt", f"{a.dataset}/source_ids_test_ophv{t}.txt")
        print(f"wrote {len(q)} queries to {out}")


if __name__ == "__main__":
    main()
