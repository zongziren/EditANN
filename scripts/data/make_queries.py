#!/usr/bin/env python3
"""Generate the validation and test queries of one dataset (paper Section 5.1).

Query constructions (--query; one per dataset, see scripts/data/prepare_queries.sh):
  noise           a database record x after e ~ U{min_edits..max_edits} random edits (insertion,
                  deletion or substitution; weights --op-weights, default uniform); the query vector is
                  v_x, and x is excluded by every method and by the ground truth (source id x).
  heldout         a held-out record (DIR/heldout_strings.txt and DIR/heldout_vectors.fvecs, never in the
                  database) unchanged; nothing is excluded (source id -1).
  heldout_string  a held-out string with the vector v_x of a database object x, drawn among the objects
                  whose string has the same digit-masked template when such objects exist, otherwise
                  uniformly; x is excluded (source id x).
Inserted and substituted symbols are drawn uniformly from the alphabet of the database strings (Unicode
code points); a substitution always changes the symbol; a deletion on an empty string becomes an
insertion; edits never create leading or trailing whitespace (the query file cannot represent it).

Sources: for each split, one generator seeded with the split's seed draws n held-out ids and n database
ids (val and test disjoint), and for heldout_string the database objects paired with the held-out strings;
the edits of noise queries are drawn afterwards from the same generator. draws() is shared with
scripts/data/make_op_queries.py, whose queries avoid every database id drawn here.

Outputs (in --dataset): query_<split>_<query>.txt ("<string> <f1> ... <f_dim>"),
source_ids_<split>_<query>.txt, query_meta_<split>_<query>.csv
(class,query,source_id,heldout_index,record_id,injected_edits,ops,true_ed,len; record_id = line of
DIR/record_ids.txt / heldout_record_ids.txt when present, else -1).
Usage: scripts/data/make_queries.py --dataset DIR --query noise|heldout|heldout_string
           [--n-val 1000] [--n-test 1000] [--seed-val 101] [--seed-test 202]
           [--max-edits 3] [--min-edits 0] [--op-weights ins,del,sub]
Standard library only.
"""
import argparse
import os
import random
import struct
import sys


def read_strings(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [line.rstrip("\n").rstrip("\r") for line in f]


def read_vector(f, idx, dim):
    rec = 4 + 4 * dim
    f.seek(idx * rec)
    buf = f.read(rec)
    d = struct.unpack_from("<i", buf, 0)[0]
    if d != dim:
        raise ValueError(f"fvecs record {idx}: dim {d} != {dim}")
    return struct.unpack_from(f"<{dim}f", buf, 4)


def fvecs_dim_and_count(path):
    with open(path, "rb") as f:
        dim = struct.unpack("<i", f.read(4))[0]
    size = os.path.getsize(path)
    rec = 4 + 4 * dim
    if size % rec:
        raise ValueError("fvecs size is not a multiple of the record size")
    return dim, size // rec


OP_WEIGHTS = None  # --op-weights ins,del,sub (None: each operation with probability 1/3)


def mutate(s, e, alphabet, rng):
    chars = list(s)
    ops = []
    for _ in range(e):
        if OP_WEIGHTS is None:
            op = rng.choice(("ins", "del", "sub"))
        else:
            op = rng.choices(("ins", "del", "sub"), weights=OP_WEIGHTS)[0]
        if not chars and op != "ins":
            op = "ins"
        if op == "ins":
            pos = rng.randint(0, len(chars))
            chars.insert(pos, rng.choice(alphabet))
        elif op == "del":
            pos = rng.randrange(len(chars))
            del chars[pos]
        else:
            pos = rng.randrange(len(chars))
            old = chars[pos]
            choices = [c for c in alphabet if c != old]
            chars[pos] = rng.choice(choices) if choices else old
        ops.append(op)
    return "".join(chars), ops


def bounded_levenshtein(a, b, k):
    """Exact Levenshtein distance if it is <= k, else k + 1 (band of width 2k + 1)."""
    if abs(len(a) - len(b)) > k:
        return k + 1
    INF = k + 1
    prev = {j: j for j in range(0, min(len(b), k) + 1)}
    for i in range(1, len(a) + 1):
        cur = {}
        lo, hi = max(0, i - k), min(len(b), i + k)
        for j in range(lo, hi + 1):
            if j == 0:
                v = i
            else:
                v = min(prev.get(j, INF) + 1, cur.get(j - 1, INF) + 1,
                        prev.get(j - 1, INF) + (a[i - 1] != b[j - 1]))
            cur[j] = min(v, INF)
        prev = cur
    return min(prev.get(len(b), INF), INF)


def mutate_trimmed(s, e, alphabet, rng):
    """mutate() that redraws until the result has no leading/trailing whitespace."""
    for _ in range(1000):
        qs, ops = mutate(s, e, alphabet, rng)
        if qs == qs.strip():
            return qs, ops
    raise ValueError("could not mutate without creating boundary whitespace")


def read_vectors(path, ids, dim):
    with open(path, "rb") as f:
        return [read_vector(f, i, dim) for i in ids]


def read_ids_file(path, n):
    if not os.path.exists(path):
        return [-1] * n
    with open(path) as f:
        r = [x.rstrip("\n") for x in f]
    # integer ids (line numbers in the raw source) stay ints; other datasets (e.g. proteingym:
    # "<DMS_id>:<mutant>") keep string ids. The id is only written to query_meta_*.csv.
    try:
        r = [int(x) for x in r]
    except ValueError:
        bad = [x for x in r if "," in x or not x]
        if bad:
            raise ValueError(f"{path}: record id {bad[0]!r} is empty or contains ','")
    if len(r) != n:
        raise ValueError(f"{path}: {len(r)} lines, expected {n}")
    return r


def draws(strings, hstr, n, cnts, seeds, paired):
    """Per split (val, test): (split, count, rng, hids, nids, hsrc). hids / nids: held-out / database ids;
    hsrc: the database objects paired with hids (only when paired, else None). rng continues with the
    edits of the split."""
    import re
    dig = re.compile(r"[0-9]+")
    fam = {}
    if paired:
        for i, s0 in enumerate(strings):
            fam.setdefault(dig.sub("0", s0), []).append(i)
    used_h, used_n = set(), set()
    for split, seed, cnt in zip(("val", "test"), seeds, cnts):
        rng = random.Random(seed)
        hids = sample_ids(len(hstr), cnt, rng, used_h)
        nids = sample_ids(n, cnt, rng, used_n)
        used_h |= set(hids)
        used_n |= set(nids)
        hsrc = None
        if paired:
            hsrc = []
            for h in hids:
                cands = [x for x in fam.get(dig.sub("0", hstr[h]), []) if x not in used_n]
                if cands:
                    x = rng.choice(cands)
                else:
                    x = rng.randrange(n)
                    while x in used_n:
                        x = rng.randrange(n)
                used_n.add(x)
                hsrc.append(x)
        yield split, cnt, rng, hids, nids, hsrc


def generate(a):
    ds = a.dataset
    strings = read_strings(os.path.join(ds, "strings.txt"))
    vec_path = os.path.join(ds, "vectors.fvecs")
    dim, n = fvecs_dim_and_count(vec_path)
    if n != len(strings):
        sys.exit(f"vectors ({n}) and strings ({len(strings)}) differ in count")
    hstr = read_strings(os.path.join(ds, "heldout_strings.txt"))
    hvec_path = os.path.join(ds, "heldout_vectors.fvecs")
    if a.query == "heldout":
        hdim, hn = fvecs_dim_and_count(hvec_path)
        if hdim != dim or hn != len(hstr):
            sys.exit("held-out vectors/strings do not match the database dimension or count")
    rec = read_ids_file(os.path.join(ds, "record_ids.txt"), n)
    hrec = read_ids_file(os.path.join(ds, "heldout_record_ids.txt"), len(hstr))
    alphabet = sorted({c for s in strings for c in s})
    print(f"n={n} dim={dim} held-out pool={len(hstr)} alphabet={len(alphabet)} code points")
    q = a.query
    for split, cnt, rng, hids, nids, hsrc in draws(strings, hstr, n, (a.n_val, a.n_test),
                                                   (a.seed_val, a.seed_test), q == "heldout_string"):
        qpath = os.path.join(ds, f"query_{split}_{q}.txt")
        spath = os.path.join(ds, f"source_ids_{split}_{q}.txt")
        mpath = os.path.join(ds, f"query_meta_{split}_{q}.csv")
        if q == "heldout":
            vecs = read_vectors(hvec_path, hids, dim)
        else:
            vecs = read_vectors(vec_path, hsrc if q == "heldout_string" else nids, dim)
        hist = {}
        with open(qpath, "w", encoding="utf-8") as qf, open(spath, "w") as sf, open(mpath, "w") as mf:
            mf.write("class,query,source_id,heldout_index,record_id,injected_edits,ops,true_ed,len\n")
            for qi in range(cnt):
                if q == "heldout":
                    h = hids[qi]
                    qs, ops, e, ed, src, hidx, rid = hstr[h], [], 0, 0, -1, h, hrec[h]
                elif q == "heldout_string":
                    qs, ops, e, ed, src, hidx, rid = hstr[hids[qi]], [], 0, -1, hsrc[qi], hids[qi], -1
                else:
                    x = nids[qi]
                    e = rng.randint(a.min_edits, a.max_edits)
                    qs, ops = mutate_trimmed(strings[x], e, alphabet, rng)
                    ed = bounded_levenshtein(qs, strings[x], max(e, 0))
                    assert ed <= e
                    src, hidx, rid = x, -1, rec[x]
                if qs != qs.strip() or "\n" in qs:
                    raise ValueError("query string cannot be written to the query file")
                qf.write(qs + " " + " ".join(f"{v:.6f}" for v in vecs[qi]) + "\n")
                sf.write(f"{src}\n")
                mf.write(f"{q},{qi},{src},{hidx},{rid},{e},{'+'.join(ops)},{ed},{len(qs)}\n")
                hist[(e, ed)] = hist.get((e, ed), 0) + 1
        print(f"{split}/{q}: {cnt} queries -> {qpath}")
        for (e, ed), c in sorted(hist.items()):
            print(f"  injected={e} true_ed={ed}: {c}")


def sample_ids(n, count, rng, exclude):
    out, seen = [], set(exclude)
    if n - len(seen) < count:
        raise ValueError("not enough objects to sample from")
    while len(out) < count:
        i = rng.randrange(n)
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--query", required=True, choices=("noise", "heldout", "heldout_string"))
    p.add_argument("--n-val", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--seed-val", type=int, default=101)
    p.add_argument("--seed-test", type=int, default=202)
    p.add_argument("--max-edits", type=int, default=3)
    p.add_argument("--min-edits", type=int, default=0, help="noise: e ~ U{min..max} (default 0)")
    p.add_argument("--op-weights", default="", help="noise: ins,del,sub weights, e.g. 0.1,0.1,0.8 "
                                                    "(default: uniform)")
    a = p.parse_args()
    global OP_WEIGHTS
    if a.op_weights:
        OP_WEIGHTS = [float(x) for x in a.op_weights.split(",")]
        if len(OP_WEIGHTS) != 3:
            sys.exit("--op-weights needs three values ins,del,sub")
    generate(a)


if __name__ == "__main__":
    main()
