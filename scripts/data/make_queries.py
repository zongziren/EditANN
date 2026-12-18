#!/usr/bin/env python3
"""Generate database-derived query sets (validation / test) for one dataset.

For each query a source object x is drawn with a fixed seed. The query string is
s_x after e random edits (insert / delete / substitute, each with probability 1/3,
e uniform in {0, ..., max_edits}); the query vector is v_x. Inserted and substituted
symbols are drawn uniformly from the alphabet of the database strings (Unicode code
points); a substitution always changes the symbol; a deletion on an empty string is
replaced by an insertion.

Outputs (in --dataset):
  query_<split>.txt       "<string> <f1> ... <f_dim>" (same format as query.txt)
  source_ids_<split>.txt  one source id per line (pass to --source-ids)
  query_meta_<split>.csv  source_id,injected_edits,true_ed,ops

Validation and test sources are disjoint (test ids exclude validation ids).
query.txt is never touched. Standard library only.

Usage (default mode "sample", used for dataset/sift at commit 2ce6522; unchanged):
  scripts/data/make_queries.py --dataset dataset/sift --n-val 1000 --n-test 1000 \
      --seed-val 101 --seed-test 202 --max-edits 3

Mode "heldout_noise" (paper Section 5.1; needs DIR/heldout_strings.txt and
DIR/heldout_vectors.fvecs, records that are NOT in the database):
  scripts/data/make_queries.py --mode heldout_noise --dataset DIR --n-val 1000 --n-test 1000 \
      --seed-val 101 --seed-test 202 --max-edits 3
  Two query classes per split, written to separate files and reported separately:
  * heldout: a held-out record's string and vector, unchanged (source not in the
    database, source id -1). Val and test use disjoint held-out records.
  * noise:   a database record x with e ~ U{0..max_edits} injected insert/delete/substitute
    operations (same mutation rule as mode "sample"); the vector is v_x and x is excluded
    (source id x) by every method and by the ground truth. Val and test sources are disjoint.
  Edits never create leading or trailing whitespace (query.txt cannot represent it).
  Outputs: query_<split>_<class>.txt, source_ids_<split>_<class>.txt,
           query_meta_<split>_<class>.csv
           (class,query,source_id,heldout_index,record_id,injected_edits,ops,true_ed,len)
  record_id = line of DIR/record_ids.txt / heldout_record_ids.txt when present (else -1).

Mode "repaired" (re-paired workloads built by scripts/data/repair_strings.py; the database holds
every vector, so there are no held-out vectors; needs DIR/heldout_strings.txt):
  * noise:   as in heldout_noise.
  * heldout_string: a held-out pool string (not in the database) as the query string; the
    query vector is v_x of a database object x, which is excluded (source id x). x is
    drawn among the objects whose string has the same digit-masked family key as the
    query string when such objects exist (aligned pairings: the family's vectors are
    close together), otherwise uniformly. Reported separately from the noise class.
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


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


OP_WEIGHTS = None  # --op-weights ins,del,sub (None: uniform rng.choice, the original rule)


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


def heldout_noise(a):
    ds = a.dataset
    strings = read_strings(os.path.join(ds, "strings.txt"))
    vec_path = os.path.join(ds, "vectors.fvecs")
    dim, n = fvecs_dim_and_count(vec_path)
    if n != len(strings):
        sys.exit(f"vectors ({n}) and strings ({len(strings)}) differ in count")
    hstr = read_strings(os.path.join(ds, "heldout_strings.txt"))
    hvec_path = os.path.join(ds, "heldout_vectors.fvecs")
    hdim, hn = fvecs_dim_and_count(hvec_path)
    if hdim != dim or hn != len(hstr):
        sys.exit("held-out vectors/strings do not match the database dimension or count")
    rec = read_ids_file(os.path.join(ds, "record_ids.txt"), n)
    hrec = read_ids_file(os.path.join(ds, "heldout_record_ids.txt"), hn)
    alphabet = sorted({c for s in strings for c in s})
    print(f"n={n} dim={dim} held-out pool={hn} alphabet={len(alphabet)} code points")
    used_h, used_n = set(), set()
    for split, seed, cnt in (("val", a.seed_val, a.n_val), ("test", a.seed_test, a.n_test)):
        rng = random.Random(seed)
        hids = sample_ids(hn, cnt, rng, used_h)
        nids = sample_ids(n, cnt, rng, used_n)
        used_h |= set(hids)
        used_n |= set(nids)
        for cls in ("heldout", "noise"):
            qpath = os.path.join(ds, f"query_{split}_{cls}.txt")
            spath = os.path.join(ds, f"source_ids_{split}_{cls}.txt")
            mpath = os.path.join(ds, f"query_meta_{split}_{cls}.csv")
            hist = {}
            vecs = read_vectors(hvec_path if cls == "heldout" else vec_path,
                                hids if cls == "heldout" else nids, dim)
            with open(qpath, "w", encoding="utf-8") as qf, open(spath, "w") as sf, open(mpath, "w") as mf:
                mf.write("class,query,source_id,heldout_index,record_id,injected_edits,ops,true_ed,len\n")
                for qi in range(cnt):
                    if cls == "heldout":
                        h = hids[qi]
                        qs, ops, e, ed, src, hidx, rid = hstr[h], [], 0, 0, -1, h, hrec[h]
                    else:
                        x = nids[qi]
                        e = rng.randint(a.min_edits, a.max_edits)
                        qs, ops = mutate_trimmed(strings[x], e, alphabet, rng)
                        ed = bounded_levenshtein(qs, strings[x], max(e, 0))
                        assert ed <= e
                        src, hidx, rid = x, -1, rec[x]
                    if qs != qs.strip() or "\n" in qs:
                        raise ValueError("query string cannot be written to query.txt")
                    qf.write(qs + " " + " ".join(f"{v:.6f}" for v in vecs[qi]) + "\n")
                    sf.write(f"{src}\n")
                    mf.write(f"{cls},{qi},{src},{hidx},{rid},{e},{'+'.join(ops)},{ed},{len(qs)}\n")
                    hist[(e, ed)] = hist.get((e, ed), 0) + 1
            print(f"{split}/{cls}: {cnt} queries -> {qpath}")
            for (e, ed), c in sorted(hist.items()):
                print(f"  injected={e} true_ed={ed}: {c}")
    print("val/test held-out records disjoint, noise sources disjoint")


def repaired(a):
    import re
    dig = re.compile(r"[0-9]+")
    ds = a.dataset
    strings = read_strings(os.path.join(ds, "strings.txt"))
    vec_path = os.path.join(ds, "vectors.fvecs")
    dim, n = fvecs_dim_and_count(vec_path)
    if n != len(strings):
        sys.exit(f"vectors ({n}) and strings ({len(strings)}) differ in count")
    hstr = read_strings(os.path.join(ds, "heldout_strings.txt"))
    fam = {}
    for i, s0 in enumerate(strings):
        fam.setdefault(dig.sub("0", s0), []).append(i)
    alphabet = sorted({c for s0 in strings for c in s0})
    print(f"n={n} dim={dim} held-out strings={len(hstr)} families={len(fam)} alphabet={len(alphabet)}")
    used_h, used_n = set(), set()
    for split, seed, cnt in (("val", a.seed_val, a.n_val), ("test", a.seed_test, a.n_test)):
        rng = random.Random(seed)
        hids = sample_ids(len(hstr), cnt, rng, used_h)
        nids = sample_ids(n, cnt, rng, used_n)
        used_h |= set(hids)
        used_n |= set(nids)
        # vector sources for the held-out strings (disjoint from the noise sources)
        hsrc, matched = [], 0
        for h in hids:
            cands = [x for x in fam.get(dig.sub("0", hstr[h]), []) if x not in used_n]
            if cands:
                x = rng.choice(cands)
                matched += 1
            else:
                x = rng.randrange(n)
                while x in used_n:
                    x = rng.randrange(n)
            used_n.add(x)
            hsrc.append(x)
        print(f"{split}/heldout_string: {matched}/{cnt} vector sources from the same family")
        for cls in ("heldout_string", "noise"):
            qpath = os.path.join(ds, f"query_{split}_{cls}.txt")
            spath = os.path.join(ds, f"source_ids_{split}_{cls}.txt")
            mpath = os.path.join(ds, f"query_meta_{split}_{cls}.csv")
            srcs = hsrc if cls == "heldout_string" else nids
            vecs = read_vectors(vec_path, srcs, dim)
            hist = {}
            with open(qpath, "w", encoding="utf-8") as qf, open(spath, "w") as sf, open(mpath, "w") as mf:
                mf.write("class,query,source_id,heldout_index,record_id,injected_edits,ops,true_ed,len\n")
                for qi in range(cnt):
                    x = srcs[qi]
                    if cls == "heldout_string":
                        qs, ops, e, ed, hidx = hstr[hids[qi]], [], 0, -1, hids[qi]
                    else:
                        e = rng.randint(a.min_edits, a.max_edits)
                        qs, ops = mutate_trimmed(strings[x], e, alphabet, rng)
                        ed = bounded_levenshtein(qs, strings[x], e)
                        assert ed <= e
                        hidx = -1
                    if qs != qs.strip() or "\n" in qs:
                        raise ValueError("query string cannot be written to query.txt")
                    qf.write(qs + " " + " ".join(f"{v:.6f}" for v in vecs[qi]) + "\n")
                    sf.write(f"{x}\n")
                    mf.write(f"{cls},{qi},{x},{hidx},-1,{e},{'+'.join(ops)},{ed},{len(qs)}\n")
                    hist[(e, ed)] = hist.get((e, ed), 0) + 1
            print(f"{split}/{cls}: {cnt} queries -> {qpath}")
            for (e, ed), c in sorted(hist.items()):
                print(f"  injected={e} true_ed={ed}: {c}")
    print("val/test held-out strings disjoint, vector sources disjoint")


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


def write_split(ds, split, ids, strings, vec_path, dim, alphabet, max_edits, rng):
    qpath = os.path.join(ds, f"query_{split}.txt")
    spath = os.path.join(ds, f"source_ids_{split}.txt")
    mpath = os.path.join(ds, f"query_meta_{split}.csv")
    hist = {}
    with open(vec_path, "rb") as vf, open(qpath, "w", encoding="utf-8") as qf, \
            open(spath, "w") as sf, open(mpath, "w") as mf:
        mf.write("source_id,injected_edits,true_ed,ops\n")
        for i in ids:
            e = rng.randint(0, max_edits)
            qs, ops = mutate(strings[i], e, alphabet, rng)
            if any(c.isspace() for c in qs):
                raise ValueError("query string contains whitespace; query.txt format cannot hold it")
            ed = levenshtein(qs, strings[i])
            v = read_vector(vf, i, dim)
            qf.write(qs + " " + " ".join(f"{x:.6f}" for x in v) + "\n")
            sf.write(f"{i}\n")
            mf.write(f"{i},{e},{ed},{'+'.join(ops)}\n")
            hist[(e, ed)] = hist.get((e, ed), 0) + 1
    print(f"{split}: {len(ids)} queries -> {qpath}")
    for (e, ed), c in sorted(hist.items()):
        print(f"  injected={e} true_ed={ed}: {c}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--n-val", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--seed-val", type=int, default=101)
    p.add_argument("--seed-test", type=int, default=202)
    p.add_argument("--max-edits", type=int, default=3)
    p.add_argument("--min-edits", type=int, default=0, help="noise class: e ~ U{min..max} (default 0)")
    p.add_argument("--op-weights", default="", help="noise class: ins,del,sub weights, e.g. 0.1,0.1,0.8 "
                                                    "(default: uniform, the original rule)")
    p.add_argument("--mode", choices=("sample", "heldout_noise", "repaired"), default="sample")
    a = p.parse_args()
    global OP_WEIGHTS
    if a.op_weights:
        OP_WEIGHTS = [float(x) for x in a.op_weights.split(",")]
        if len(OP_WEIGHTS) != 3:
            sys.exit("--op-weights needs three values ins,del,sub")
    if a.mode == "heldout_noise":
        heldout_noise(a)
        return
    if a.mode == "repaired":
        repaired(a)
        return

    strings = read_strings(os.path.join(a.dataset, "strings.txt"))
    vec_path = os.path.join(a.dataset, "vectors.fvecs")
    dim, n = fvecs_dim_and_count(vec_path)
    if n != len(strings):
        sys.exit(f"vectors ({n}) and strings ({len(strings)}) differ in count")
    alphabet = sorted({c for s in strings for c in s})
    print(f"n={n} dim={dim} alphabet={len(alphabet)} code points")

    rng_val = random.Random(a.seed_val)
    val_ids = sample_ids(n, a.n_val, rng_val, ())
    write_split(a.dataset, "val", val_ids, strings, vec_path, dim, alphabet, a.max_edits, rng_val)

    rng_test = random.Random(a.seed_test)
    test_ids = sample_ids(n, a.n_test, rng_test, val_ids)
    write_split(a.dataset, "test", test_ids, strings, vec_path, dim, alphabet, a.max_edits, rng_test)
    assert not set(val_ids) & set(test_ids)


if __name__ == "__main__":
    main()
