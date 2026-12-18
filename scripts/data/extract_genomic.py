#!/usr/bin/env python3
"""Genomic dataset candidates: extract ACGT strings for screening.

Sources (downloaded into dataset/genomic_raw/<src>/, see dataset/README.md):
  influenza : NCBI Influenza Virus Resource FTP influenza.fna.gz (all influenza nucleotide
              sequences in GenBank; snapshot Last-Modified 2020-10-13)
  silva     : SILVA 138.2 SSURef NR99 (RNA alphabet; U -> T)
  gg2       : Greengenes2 2022.10 seqs.fna.gz (16S V4 ASVs + full-length backbone)
  oas       : Observed Antibody Space (OAS) unpaired, one study (--study, default Eliyahu_2018;
              human BCR heavy chains, CC BY 4.0): field sequence_alignment (the V(D)J region of the read) of
              productive rows (productive == T); id = <run>_<isotype>:<row>
  grch38    : GRCh38 no-alt analysis set; random 150 bp windows of chr1-22, X, Y
              (soft-masked lowercase is upper-cased; windows containing N are skipped)
Character rule: sequences are upper-cased; any sequence (or window) containing a
character outside ACGT (N or IUPAC ambiguity codes) is DROPPED (counted in the json).
Exact duplicates are removed (first occurrence kept); the distinct strings are shuffled
with --seed and written one per line, with a parallel ids file (FASTA header id).
Usage: extract_genomic.py <src> --out DIR [--seed 1] [--max N] [--windows N --wlen 150]
Writes DIR/<src>_strings.txt, DIR/<src>_ids.txt, DIR/<src>_extract.json.
"""
import argparse
import gzip
import json
import os
import random
import re
import sys

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "genomic_raw")
ACGT = re.compile(r"^[ACGT]+$")


def fasta(path):
    name, parts = None, []
    with gzip.open(path, "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts)
                name, parts = line[1:].strip(), []
            else:
                parts.append(line.strip())
    if name is not None:
        yield name, "".join(parts)


OAS_STUDY = "Eliyahu_2018"


def seq_records(src):
    if src == "influenza":
        for h, s in fasta(os.path.join(RAW, "influenza", "influenza.fna.gz")):
            acc = h.split("|")[3] if h.startswith("gi|") and h.count("|") >= 4 else h.split()[0]
            yield acc, s.upper()
    elif src == "silva":
        for h, s in fasta(os.path.join(RAW, "silva", "SILVA_138.2_SSURef_NR99_tax_silva.fasta.gz")):
            yield h.split()[0], s.upper().replace("U", "T")
    elif src == "gg2":
        for h, s in fasta(os.path.join(RAW, "gg2", "2022.10.seqs.fna.gz")):
            yield h.split()[0], s.upper()
    elif src == "oas":
        import glob
        import multiprocessing as mp
        files = sorted(glob.glob(os.path.join(RAW, "oas", OAS_STUDY, "*.csv.gz")))
        with mp.Pool(16) as pool:
            for recs in pool.imap(oas_file, files):
                yield from recs
    else:
        raise ValueError(src)


def oas_file(path):
    import csv
    base = os.path.basename(path).replace(".csv.gz", "")
    out = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        f.readline()  # metadata line (JSON)
        rd = csv.reader(f)
        hdr = next(rd)
        i_seq, i_prod = hdr.index("sequence_alignment"), hdr.index("productive")
        for r, row in enumerate(rd):
            if row[i_prod] != "T":
                continue
            out.append((f"{base}:{r}", row[i_seq].upper()))
    return out


def grch38_windows(n, wlen, seed):
    keep = {f"chr{i}" for i in list(range(1, 23)) + ["X", "Y"]}
    chroms = {}
    for h, s in fasta(os.path.join(RAW, "grch38", "GCA_000001405.15_GRCh38_no_alt_analysis_set.fna.gz")):
        c = h.split()[0]
        if c in keep:
            chroms[c] = s.upper()
            print(f"loaded {c} {len(s)}", file=sys.stderr)
    names = sorted(chroms)
    lens = [len(chroms[c]) - wlen + 1 for c in names]
    total = sum(lens)
    rng = random.Random(seed)
    seen, out, tried, rejected = set(), [], 0, 0
    while len(out) < n:
        tried += 1
        r = rng.randrange(total)
        for c, L in zip(names, lens):
            if r < L:
                break
            r -= L
        w = chroms[c][r:r + wlen]
        if not ACGT.match(w):
            rejected += 1
            continue
        if w in seen:
            continue
        seen.add(w)
        out.append((f"{c}:{r}", w))
    return out, {"windows_tried": tried, "rejected_non_acgt": rejected, "genome_positions": total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", choices=["influenza", "silva", "gg2", "grch38", "oas"])
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max", type=int, default=0, help="keep at most N distinct strings after shuffling")
    p.add_argument("--windows", type=int, default=2000000)
    p.add_argument("--wlen", type=int, default=150)
    p.add_argument("--study", default="Eliyahu_2018", help="oas: study directory under genomic_raw/oas/")
    p.add_argument("--name", default="", help="output prefix (default: src)")
    a = p.parse_args()
    global OAS_STUDY
    OAS_STUDY = a.study
    pref = a.name or a.src
    os.makedirs(a.out, exist_ok=True)
    info = {"src": a.src, "study": a.study if a.src == "oas" else None, "seed": a.seed, "rule": "upper-case; drop sequences with any non-ACGT character; exact dedupe"}
    if a.src == "grch38":
        recs, extra = grch38_windows(a.windows, a.wlen, a.seed)
        info.update(extra)
        info["wlen"] = a.wlen
    else:
        seen, recs, total, bad = set(), [], 0, 0
        for rid, s in seq_records(a.src):
            total += 1
            if not s or not ACGT.match(s):
                bad += 1
                continue
            if s in seen:
                continue
            seen.add(s)
            recs.append((rid, s))
        info.update({"records": total, "dropped_non_acgt": bad, "distinct": len(recs)})
        rng = random.Random(a.seed)
        rng.shuffle(recs)
    if a.max and len(recs) > a.max:
        recs = recs[: a.max]
    lens = sorted(len(s) for _, s in recs)
    q = lambda f: lens[min(len(lens) - 1, int(f * (len(lens) - 1)))]
    info.update({"written": len(recs), "len_min": lens[0], "len_p10": q(0.1), "len_p50": q(0.5), "len_p90": q(0.9),
                 "len_p99": q(0.99), "len_max": lens[-1], "len_mean": sum(lens) / len(lens)})
    with open(os.path.join(a.out, f"{pref}_strings.txt"), "w") as g, open(os.path.join(a.out, f"{pref}_ids.txt"), "w") as h:
        for rid, s in recs:
            g.write(s + "\n")
            h.write(rid + "\n")
    json.dump(info, open(os.path.join(a.out, f"{pref}_extract.json"), "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
