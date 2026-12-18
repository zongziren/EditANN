#!/usr/bin/env python3
"""UniParc E. coli gene-family variants -> EditANN dataset (strings = protein sequences,
vectors = sentence embedding of the record's annotation text; weakly correlated with the string).

Input: the per-gene UniParc downloads (result/phase5/d/uniparc_download.py) reduced by
result/phase5/d/uniparc_extract.py to <pool>_strings.txt (distinct sequences, shuffled with seed 1)
and <pool>_meta.tsv (upi, gene_family, text), same line order.
Steps (deterministic):
  1. keep records with --min-len <= |s| (so no object is short for the chosen T, ell);
  2. in pool order, the first --n-heldout kept records are the held-out pool (never in the
     database), the next --n records are the database.
Output (in --out): strings.txt, context.txt (embedding text), record_ids.txt ("<upi>:<gene>"),
heldout_strings.txt, heldout_context.txt, heldout_record_ids.txt, prepare.json.
Vectors: scripts/embed_texts.py --in context.txt --out vectors.fvecs (and heldout_*).
Usage: prepare.py --pool dataset/uniprot_survey/uniparc_full --out DIR --n 1000000
                  [--n-heldout 4000] [--min-len 100]
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True)
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--n", type=int, default=1000000)
ap.add_argument("--n-heldout", type=int, default=4000)
ap.add_argument("--min-len", type=int, default=100)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
seqs = open(a.pool + "_strings.txt").read().split("\n")
meta = open(a.pool + "_meta.tsv").read().split("\n")[1:]
kept = [(s, m.split("\t")) for s, m in zip(seqs, meta) if s and len(s) >= a.min_len]
if len(kept) < a.n + a.n_heldout:
    raise SystemExit(f"pool has {len(kept)} records >= min-len, need {a.n + a.n_heldout}")
parts = {"heldout_": kept[:a.n_heldout], "": kept[a.n_heldout:a.n_heldout + a.n]}
fams = {}
for pre, recs in parts.items():
    with open(os.path.join(a.out, pre + "strings.txt"), "w") as fs, \
         open(os.path.join(a.out, pre + "context.txt"), "w") as fc, \
         open(os.path.join(a.out, pre + "record_ids.txt"), "w") as fr:
        for s, (upi, gene, text) in recs:
            fs.write(s + "\n")
            fc.write(text.replace("\n", " ") + "\n")
            fr.write(f"{upi}:{gene}\n")
            if not pre:
                fams[gene] = fams.get(gene, 0) + 1
L = sorted(len(s) for s, _ in parts[""])
json.dump({"pool": a.pool, "pool_records": len(seqs) - (seqs[-1] == ""), "kept_min_len": len(kept),
           "min_len": a.min_len, "database": len(parts[""]), "heldout": len(parts["heldout_"]),
           "families_in_database": len(fams), "largest_family": max(fams.values()),
           "length": {"min": L[0], "p50": L[len(L) // 2], "p99": L[int(0.99 * (len(L) - 1))], "max": L[-1]}},
          open(os.path.join(a.out, "prepare.json"), "w"), indent=1)
print(f"database {len(parts[''])}, heldout {len(parts['heldout_'])}, families {len(fams)} -> {a.out}")
