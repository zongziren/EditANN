#!/usr/bin/env python3
"""Section 5.3: test queries of one edit-operation type for one dataset.

Four query sets per dataset, 1000 test queries each: ins (insertions only), del (deletions only),
sub (substitutions only), mix (each edit drawn uniformly from the three). A query takes a database
record x (drawn with a fixed seed, disjoint from the other three sets and from every database id drawn
for the val/test queries by scripts/data/make_queries.py with its default seeds and counts and the
dataset's --query construction), applies e ~ U{1..max_edits} edits of the type with the mutation rule of
make_queries.py (inserted / substituted symbols uniform over the database alphabet, a substitution always
changes the symbol, no leading or trailing whitespace), and keeps v_x as the query vector; x is excluded
by every method and by the ground truth.
Outputs (in --dataset; existing files are never overwritten):
  query_test_op<type>.txt, source_ids_test_op<type>.txt,
  query_meta_test_op<type>.csv (class,query,source_id,injected_edits,ops,true_ed,len)
Usage: python3 scripts/data/make_op_queries.py --dataset dataset/<name> --query <construction> --max-edits <tau_max>
           [--seed 606]
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import make_queries as mq  # noqa: E402

TYPES = {"ins": [1, 0, 0], "del": [0, 1, 0], "sub": [0, 0, 1], "mix": None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--query", required=True, choices=("noise", "heldout", "heldout_string"),
                   help="construction of the dataset's val/test queries (make_queries.py --query)")
    p.add_argument("--max-edits", type=int, required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=606)
    a = p.parse_args()
    ds = a.dataset
    outs = [os.path.join(ds, f"{k}_test_op{t}.{e}") for t in TYPES
            for k, e in (("query", "txt"), ("source_ids", "txt"), ("query_meta", "csv"))]
    if any(os.path.exists(f) for f in outs):
        sys.exit("refusing to overwrite existing op query files in " + ds)
    strings = mq.read_strings(os.path.join(ds, "strings.txt"))
    vec_path = os.path.join(ds, "vectors.fvecs")
    dim, n = mq.fvecs_dim_and_count(vec_path)
    if n != len(strings):
        sys.exit(f"vectors ({n}) and strings ({len(strings)}) differ in count")
    hstr = mq.read_strings(os.path.join(ds, "heldout_strings.txt"))
    used = set()
    for _, _, _, _, nids, hsrc in mq.draws(strings, hstr, n, (1000, 1000), (101, 202), a.query == "heldout_string"):
        used |= set(nids) | set(hsrc or [])
    alphabet = sorted({c for s in strings for c in s})
    rng = random.Random(a.seed)
    print(f"n={n} dim={dim} alphabet={len(alphabet)} excluded sources={len(used)}")
    for t, w in TYPES.items():
        mq.OP_WEIGHTS = w
        ids = mq.sample_ids(n, a.n, rng, used)
        used |= set(ids)
        vecs = mq.read_vectors(vec_path, ids, dim)
        hist = {}
        with open(os.path.join(ds, f"query_test_op{t}.txt"), "w", encoding="utf-8") as qf, \
                open(os.path.join(ds, f"source_ids_test_op{t}.txt"), "w") as sf, \
                open(os.path.join(ds, f"query_meta_test_op{t}.csv"), "w") as mf:
            mf.write("class,query,source_id,injected_edits,ops,true_ed,len\n")
            for qi, x in enumerate(ids):
                e = rng.randint(1, a.max_edits)
                qs, ops = mq.mutate_trimmed(strings[x], e, alphabet, rng)
                if w is not None and any(o != t for o in ops):
                    # mutate() turns a deletion/substitution on an empty string into an insertion
                    print(f"  note: query {qi} of op{t} has ops {ops}")
                ed = mq.bounded_levenshtein(qs, strings[x], e)
                assert ed <= e
                if qs != qs.strip() or "\n" in qs:
                    raise ValueError("query string cannot be written to query.txt")
                qf.write(qs + " " + " ".join(f"{v:.6f}" for v in vecs[qi]) + "\n")
                sf.write(f"{x}\n")
                mf.write(f"op{t},{qi},{x},{e},{'+'.join(ops)},{ed},{len(qs)}\n")
                hist[ed] = hist.get(ed, 0) + 1
        print(f"op{t}: {a.n} queries; true_ed histogram {sorted(hist.items())}")


if __name__ == "__main__":
    main()
