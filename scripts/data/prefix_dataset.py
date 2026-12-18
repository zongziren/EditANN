#!/usr/bin/env python3
"""Make a nested prefix dataset: the first N objects of a larger
dataset built by scripts/data/logdata.py sample + embed_texts.py (same seed, so the prefix is
exactly the database logdata.py would sample for N), with the SAME held-out pool.
Copies (never links, since it is a prefix) strings.txt, record_ids.txt, context.txt and the
first N records of vectors.fvecs; copies the held-out files unchanged; writes prefix.json.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, required=True)
    a = p.parse_args()
    pj = os.path.join(a.out, "prefix.json")
    if os.path.exists(pj):
        old = json.load(open(pj))
        if old.get("n") == a.n and old.get("src") == os.path.basename(os.path.normpath(a.src)):
            print(f"{a.out}: already the first {a.n} objects of {a.src}; not rewritten")
            return
        raise SystemExit(f"{a.out} exists with different parameters {old}")
    os.makedirs(a.out, exist_ok=True)
    vs = os.path.join(a.src, "vectors.fvecs")
    with open(vs, "rb") as f:
        dim = struct.unpack("<i", f.read(4))[0]
    rec = 4 + 4 * dim
    total = os.path.getsize(vs) // rec
    if a.n > total:
        raise SystemExit(f"{a.src} has only {total} objects")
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
    json.dump(dict(src=os.path.basename(os.path.normpath(a.src)), n=a.n, dim=dim, total_in_src=total),
              open(pj, "w"), indent=1)  # written last: marks the prefix as complete
    print(f"{a.out}: first {a.n} of {total} objects of {a.src}")


if __name__ == "__main__":
    main()
