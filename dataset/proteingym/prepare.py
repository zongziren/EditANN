#!/usr/bin/env python3
"""ProteinGym v1.3 DMS substitution variants -> EditANN dataset.

Input:  raw/DMS_ProteinGym_substitutions.zip, raw/DMS_substitutions.csv (Zenodo record 15293562).
Steps (all deterministic, --seed):
  1. read every assay CSV (assays in DMS_id order, rows in file order); object string =
     mutated_sequence (amino-acid letters; Unicode code points = ASCII here);
  2. exact duplicates removed: the vector is a function of the sequence (ESM-2 embedding of the
     same string), so two rows with the same mutated_sequence are the same record; the first
     occurrence (assay order, row order) is kept;
  3. stratified by assay: from each assay at most --cap distinct variants, chosen by a seeded
     shuffle of that assay's variants (so one large assay cannot dominate);
  4. the pooled selection is shuffled with --seed; the first --n-heldout records are the
     held-out pool (never in the database), the rest is the database.
Output (in this directory): strings.txt, record_ids.txt ("<DMS_id>:<mutant>"),
heldout_strings.txt, heldout_record_ids.txt, prepare.json (counts, settings, per-assay counts).
"""
import argparse
import csv
import io
import json
import os
import random
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cap", type=int, default=5000)
    p.add_argument("--n-heldout", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()
    raw = os.path.join(HERE, "raw")
    ref = list(csv.DictReader(open(os.path.join(raw, "DMS_substitutions.csv"), encoding="utf-8")))
    z = zipfile.ZipFile(os.path.join(raw, "DMS_ProteinGym_substitutions.zip"))
    members = {os.path.basename(n): n for n in z.namelist() if n.endswith(".csv")}
    seen = set()
    per_assay = {}
    rows_total = 0
    for r in sorted(ref, key=lambda r: r["DMS_id"]):
        name = members[r["DMS_filename"]]
        keep = []
        for row in csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8")):
            rows_total += 1
            s = row["mutated_sequence"]
            if s in seen:
                continue
            seen.add(s)
            keep.append((f"{r['DMS_id']}:{row['mutant']}", s))
        per_assay[r["DMS_id"]] = keep
    distinct = len(seen)
    del seen
    pool = []
    counts = {}
    for i, (aid, keep) in enumerate(per_assay.items()):
        rng = random.Random(a.seed * 1000003 + i)
        idx = list(range(len(keep)))
        rng.shuffle(idx)
        sel = sorted(idx[:a.cap])
        counts[aid] = {"distinct": len(keep), "selected": len(sel)}
        pool.extend(keep[j] for j in sel)
    random.Random(a.seed).shuffle(pool)
    held, db = pool[:a.n_heldout], pool[a.n_heldout:]
    for prefix, part in (("", db), ("heldout_", held)):
        with open(os.path.join(a.out, f"{prefix}strings.txt"), "w", encoding="utf-8", newline="") as f:
            f.writelines(s + "\n" for _, s in part)
        with open(os.path.join(a.out, f"{prefix}record_ids.txt"), "w", encoding="utf-8", newline="") as f:
            f.writelines(rid + "\n" for rid, _ in part)
    alphabet = sorted(set("".join(s for _, s in pool)))
    lens = sorted(len(s) for _, s in pool)
    info = {"rows_total": rows_total, "distinct_sequences": distinct, "assays": len(per_assay),
            "cap": a.cap, "seed": a.seed, "selected": len(pool), "database": len(db), "heldout": len(held),
            "alphabet": "".join(alphabet),
            "length": {"min": lens[0], "p50": lens[len(lens) // 2], "p99": lens[int(len(lens) * 0.99)], "max": lens[-1]},
            "per_assay": counts}
    json.dump(info, open(os.path.join(a.out, "prepare.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "per_assay"}), file=sys.stderr)


if __name__ == "__main__":
    main()
