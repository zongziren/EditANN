#!/usr/bin/env python3
"""Make a nested prefix dataset: the first N objects of a larger
dataset built by scripts/data/logdata.py sample + embed_texts.py (same seed, so the prefix is
exactly the database logdata.py would sample for N), with the SAME held-out pool.
Copies (never links, since it is a prefix) strings.txt, record_ids.txt, context.txt and the
first N records of vectors.fvecs; copies the held-out files unchanged; writes prefix.json.
An existing output directory is reused only if its files match (checked, not taken from prefix.json).
Usage: prefix_dataset.py --src DIR --out DIR --n N
"""
import argparse
import json
import os
import shutil
import struct


def head_lines(src, dst, n):
    with open(src, encoding="utf-8", newline="") as f, open(dst, "w", encoding="utf-8", newline="") as g:
        for i, line in enumerate(f):
            if i >= n:
                break
            g.write(line)


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def complete(src, out, n, rec):
    """True if every output file exists and matches the first n objects of src (line counts, vector file
    size and first record, held-out files identical in size)."""
    for name in ("strings.txt", "record_ids.txt", "context.txt"):
        p = os.path.join(out, name)
        if os.path.exists(os.path.join(src, name)) and (not os.path.exists(p) or count_lines(p) != n):
            return False
    v = os.path.join(out, "vectors.fvecs")
    if not os.path.exists(v) or os.path.getsize(v) != n * rec:
        return False
    with open(v, "rb") as f, open(os.path.join(src, "vectors.fvecs"), "rb") as g:
        if f.read(rec) != g.read(rec):
            return False
    for name in ("heldout_strings.txt", "heldout_record_ids.txt", "heldout_context.txt", "heldout_vectors.fvecs"):
        s = os.path.join(src, name)
        if os.path.exists(s) and (not os.path.exists(os.path.join(out, name)) or
                                  os.path.getsize(os.path.join(out, name)) != os.path.getsize(s)):
            return False
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, required=True)
    a = p.parse_args()
    pj = os.path.join(a.out, "prefix.json")
    src_name = os.path.basename(os.path.normpath(a.src))
    if os.path.exists(pj):  # the manifest of a previous run (also shipped with the repository)
        old = json.load(open(pj))
        if old.get("n") != a.n or old.get("src") != src_name:
            raise SystemExit(f"{a.out} holds a prefix with different parameters {old}")
    os.makedirs(a.out, exist_ok=True)
    vs = os.path.join(a.src, "vectors.fvecs")
    with open(vs, "rb") as f:
        dim = struct.unpack("<i", f.read(4))[0]
    rec = 4 + 4 * dim
    total = os.path.getsize(vs) // rec
    if a.n > total:
        raise SystemExit(f"{a.src} has only {total} objects")
    if complete(a.src, a.out, a.n, rec):
        print(f"{a.out}: already the first {a.n} objects of {a.src} (files checked); not rewritten")
        return
    for name in ("strings.txt", "record_ids.txt", "context.txt"):
        head_lines(os.path.join(a.src, name), os.path.join(a.out, name), a.n)
    with open(vs, "rb") as f, open(os.path.join(a.out, "vectors.fvecs"), "wb") as g:
        left = a.n * rec
        while left:
            b = f.read(min(left, 1 << 24))
            g.write(b)
            left -= len(b)
    for name in ("heldout_strings.txt", "heldout_record_ids.txt", "heldout_context.txt", "heldout_vectors.fvecs",
                 "vectors.fvecs.json", "heldout_vectors.fvecs.json"):
        if os.path.exists(os.path.join(a.src, name)):
            shutil.copyfile(os.path.join(a.src, name), os.path.join(a.out, name))
    json.dump(dict(src=src_name, n=a.n, dim=dim, total_in_src=total), open(pj, "w"), indent=1)
    print(f"{a.out}: first {a.n} of {total} objects of {a.src}")


if __name__ == "__main__":
    main()
