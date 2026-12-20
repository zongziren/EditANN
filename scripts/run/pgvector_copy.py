#!/usr/bin/env python3
"""pgvector baseline (Section 5.2): write one dataset as PostgreSQL COPY text rows "id<TAB>s<TAB>[v1,...,vd]" to stdout.

id = row index (the object id every other method uses), s = the string of strings.txt (UTF-8, COPY-escaped),
v = the vector of vectors.fvecs printed with 9 significant digits (round-trips float32 exactly).
PostgreSQL text cannot hold U+0000, so it is written as U+E000 (pgvector_bench maps query strings the same way);
the script stops if U+E000 already occurs in a string, so the mapping keeps every edit distance.
Usage: python3 scripts/run/pgvector_copy.py dataset/<name> | psql ... -c "COPY t(id, s, v) FROM STDIN"
"""
import sys

import numpy as np


def esc(s):
    if "\ue000" in s:
        sys.exit("a string contains U+E000 (used as the stand-in for U+0000)")
    s = s.replace("\x00", "\ue000")
    return s.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def main():
    d = sys.argv[1]
    raw = np.fromfile(f"{d}/vectors.fvecs", dtype=np.int32)
    dim = int(raw[0])
    vec = raw.reshape(-1, dim + 1)[:, 1:].view(np.float32)
    out = sys.stdout
    with open(f"{d}/strings.txt", encoding="utf-8", newline="\n") as f:
        for i, line in enumerate(f):
            s = line[:-1] if line.endswith("\n") else line
            v = ",".join(f"{x:.9g}" for x in vec[i].tolist())
            out.write(f"{i}\t{esc(s)}\t[{v}]\n")
    if i + 1 != vec.shape[0]:
        sys.exit(f"strings ({i + 1}) and vectors ({vec.shape[0]}) differ in count")


if __name__ == "__main__":
    main()
