#!/usr/bin/env python3
"""oas_turner_1m: database / held-out split of OAS Turner_2021 heavy chains.

Input: dataset/genomic_extract/oas_turner_strings.txt and oas_turner_ids.txt, written by
    python3 -I scripts/data/extract_genomic.py oas --study Turner_2021 --name oas_turner --out dataset/genomic_extract --seed 1
(productive rows, field sequence_alignment, upper-case, sequences with any non-ACGT character
dropped, exact duplicates removed, shuffled with seed 1).
Output: the first --n (1,000,000) shuffled distinct sequences are the database (strings.txt,
record_ids.txt), the next --n-heldout (2,000) the held-out pool (heldout_strings.txt,
heldout_record_ids.txt). Writes prepare.json.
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
    a = p.parse_args()
    s = open(os.path.join(EXTRACT, "oas_turner_strings.txt")).read().split("\n")[:-1]
    ids = open(os.path.join(EXTRACT, "oas_turner_ids.txt")).read().split("\n")[:-1]
    assert len(s) == len(ids) and len(s) >= a.n + a.n_heldout
    for name, lo, hi in (("", 0, a.n), ("heldout_", a.n, a.n + a.n_heldout)):
        with open(os.path.join(HERE, name + "strings.txt"), "w") as f:
            f.write("\n".join(s[lo:hi]) + "\n")
        with open(os.path.join(HERE, name + "record_ids.txt"), "w") as f:
            f.write("\n".join(ids[lo:hi]) + "\n")
    lens = sorted(len(x) for x in s[:a.n])
    json.dump({"source_distinct": len(s), "n": a.n, "n_heldout": a.n_heldout,
               "len_min": lens[0], "len_p50": lens[len(lens) // 2], "len_max": lens[-1],
               "alphabet": sorted({c for x in s[:a.n] for c in x})},
              open(os.path.join(HERE, "prepare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
