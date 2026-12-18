#!/usr/bin/env python3
"""Re-paired workloads (paper Section 5.1): strings from a string pool paired
with the vectors of an existing vector dataset (e.g. SIFT1M, GIST1M).

The database keeps ALL vectors of --vectors (vectors.fvecs is a symbolic link, never a
copy). n = number of vectors; n strings are drawn (seeded, without replacement) from the
pool, plus a held-out string pool of --n-heldout further pool strings that are not in the
database.

Pairing modes
  random   strings are shuffled and paired with vectors in id order (no relation).
  aligned  vectors are clustered with seeded k-means (--clusters, Lloyd iterations on a
           seeded sample of --kmeans-sample vectors, then every vector assigned to its
           nearest centroid); strings are grouped into families (key = the string with every
           run of decimal digits replaced by "0", i.e. messages that differ only in numbers);
           vectors are ordered by (cluster, id) and strings by (family size desc, family key,
           pool index); the i-th string is paired with the i-th vector, so every family
           occupies a contiguous run of vectors inside one or a few neighbouring clusters
           and family members get nearby vectors.
Outputs in --out: vectors.fvecs -> symlink, strings.txt, pool_ids.txt (pool line of each
object), heldout_strings.txt, heldout_pool_ids.txt, cluster_ids.txt (aligned only),
repair.json (parameters, counts).
Queries for these workloads are made by make_queries.py --mode repaired (see there).
"""
import argparse
import json
import os
import random
import re
import struct
import sys

DIG = re.compile(r"[0-9]+")


def read_lines(p):
    with open(p, encoding="utf-8", newline="") as f:
        return [l.rstrip("\n") for l in f]


def fvecs_dim_count(p):
    with open(p, "rb") as f:
        d = struct.unpack("<i", f.read(4))[0]
    return d, os.path.getsize(p) // (4 + 4 * d)


def load_fvecs(p):
    import numpy as np
    d, n = fvecs_dim_count(p)
    a = np.fromfile(p, dtype=np.float32).reshape(n, d + 1)
    return a[:, 1:]


def kmeans_assign(X, k, sample, iters, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    S = X[rng.choice(len(X), size=min(sample, len(X)), replace=False)].astype(np.float32)
    C = S[rng.choice(len(S), size=k, replace=False)].copy()

    def assign(P):
        out = np.empty(len(P), dtype=np.int64)
        cn = (C * C).sum(1)
        for i in range(0, len(P), 65536):
            B = P[i:i + 65536]
            d = cn[None, :] - 2.0 * B @ C.T
            out[i:i + 65536] = d.argmin(1)
        return out

    for _ in range(iters):
        a = assign(S)
        for c in range(k):
            m = a == c
            if m.any():
                C[c] = S[m].mean(0)
            else:
                C[c] = S[rng.integers(len(S))]
    return assign(X.astype(np.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vectors", required=True)
    p.add_argument("--pool", required=True, help="string pool, one string per line")
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("random", "aligned"), required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n-heldout", type=int, default=2000)
    p.add_argument("--clusters", type=int, default=1000)
    p.add_argument("--kmeans-sample", type=int, default=200000)
    p.add_argument("--kmeans-iters", type=int, default=10)
    a = p.parse_args()
    dim, n = fvecs_dim_count(a.vectors)
    pool = read_lines(a.pool)
    if len(pool) < n + a.n_heldout:
        sys.exit(f"pool has {len(pool)} strings, need {n} + {a.n_heldout}")
    rng = random.Random(a.seed)
    pick = rng.sample(range(len(pool)), n + a.n_heldout)
    held, dbp = pick[:a.n_heldout], pick[a.n_heldout:]
    os.makedirs(a.out, exist_ok=True)
    meta = dict(vectors=os.path.abspath(a.vectors), pool=os.path.abspath(a.pool), mode=a.mode, seed=a.seed,
                n=n, dim=dim, n_heldout=a.n_heldout)
    if a.mode == "random":
        order = dbp[:]
        rng.shuffle(order)
    else:
        X = load_fvecs(a.vectors)
        cl = kmeans_assign(X, a.clusters, a.kmeans_sample, a.kmeans_iters, a.seed)
        vorder = sorted(range(n), key=lambda i: (int(cl[i]), i))
        fam = {}
        for j in dbp:
            fam.setdefault(DIG.sub("0", pool[j]), []).append(j)
        fams = sorted(fam.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        sorder = [j for _, members in fams for j in sorted(members)]
        order = [None] * n
        for vi, sj in zip(vorder, sorder):
            order[vi] = sj
        with open(os.path.join(a.out, "cluster_ids.txt"), "w") as f:
            f.writelines(f"{int(c)}\n" for c in cl)
        meta.update(clusters=a.clusters, kmeans_sample=a.kmeans_sample, kmeans_iters=a.kmeans_iters,
                    families=len(fams), largest_family=len(fams[0][1]) if fams else 0)
    link = os.path.join(a.out, "vectors.fvecs")
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(a.vectors), link)
    with open(os.path.join(a.out, "strings.txt"), "w", encoding="utf-8") as f:
        f.writelines(pool[j] + "\n" for j in order)
    with open(os.path.join(a.out, "pool_ids.txt"), "w") as f:
        f.writelines(f"{j}\n" for j in order)
    with open(os.path.join(a.out, "heldout_strings.txt"), "w", encoding="utf-8") as f:
        f.writelines(pool[j] + "\n" for j in held)
    with open(os.path.join(a.out, "heldout_pool_ids.txt"), "w") as f:
        f.writelines(f"{j}\n" for j in held)
    with open(os.path.join(a.out, "repair.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta), file=sys.stderr)


if __name__ == "__main__":
    main()
