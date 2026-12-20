#!/usr/bin/env python3
"""gg2_v4l150_1m: Greengenes2 2022.10 16S V4 ASVs of length 150.

Input: dataset/genomic_extract/gg2_strings.txt and gg2_ids.txt, written by
    python3 -I scripts/data/extract_genomic.py gg2 --out dataset/genomic_extract --seed 1
(2022.10.seqs.fna.gz; upper-case; sequences with any non-ACGT character dropped; exact
duplicates removed; shuffled with seed 1). Only sequences of length exactly 150 are kept
(the largest length class, 8,337,254 distinct; mixing the 90/100/150 bp trims lowers the
selectivity because strings of different lengths cannot be within a small edit distance).
The first --n (1,000,000) are the database, the next --n-heldout (2,000) the held-out pool.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRACT = os.path.join(HERE, "..", "genomic_extract")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000000)
    p.add_argument("--n-heldout", type=int, default=2000)
    p.add_argument("--length", type=int, default=150)
    a = p.parse_args()
    need = a.n + a.n_heldout
    s, ids = [], []
    with open(os.path.join(EXTRACT, "gg2_strings.txt")) as f, open(os.path.join(EXTRACT, "gg2_ids.txt")) as g:
        for x, i in zip(f, g):
            x = x.rstrip("\n")
            if len(x) == a.length:
                s.append(x)
                ids.append(i.rstrip("\n"))
                if len(s) == need:
                    break
    assert len(s) == need
    for name, lo, hi in (("", 0, a.n), ("heldout_", a.n, need)):
        with open(os.path.join(HERE, name + "strings.txt"), "w") as f:
            f.write("\n".join(s[lo:hi]) + "\n")
        with open(os.path.join(HERE, name + "record_ids.txt"), "w") as f:
            f.write("\n".join(ids[lo:hi]) + "\n")
    json.dump({"n": a.n, "n_heldout": a.n_heldout, "length": a.length}, open(os.path.join(HERE, "prepare.json"), "w"))


if __name__ == "__main__":
    main()
