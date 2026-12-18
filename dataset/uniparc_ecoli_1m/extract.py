# Extract distinct sequences + embedding text from the per-gene UniParc downloads.
# Genes are read in the download order (genes.txt) up to --max-genes (missing files are skipped and listed);
# a sequence seen twice keeps its first record. Output order is shuffled with --seed.
# Text for the vector (--text v1): first 3 protein names; first 5 gene names / locus tags; first 3
# organisms. --text v2: first 3 protein names; first 5 organisms; first 12 gene names / locus tags
# (short enough for the 128-token encoder limit).
# --dedup-text: keep only the first record of every distinct text (no two objects share a vector).
# Usage: python3 -I uniparc_extract.py <download_dir> <out_prefix> [--max-genes N] [--seed 1]
#                                       [--text v1|v2] [--dedup-text] [--min-len 0]
import gzip, os, random, sys
d, out = sys.argv[1], sys.argv[2]
arg = lambda k, v: type(v)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else v
max_genes = arg("--max-genes", 10 ** 9)
seed = arg("--seed", 1)
tv = arg("--text", "v1")
dedup = "--dedup-text" in sys.argv
min_len = arg("--min-len", 0)
texts = set()
genes = open(os.path.join(d, "genes.txt")).read().split()
rows, fam, used, missing = {}, {}, 0, []
for g in genes[:max_genes]:
    f = os.path.join(d, f"uniparc_{g}.tsv.gz")
    if not os.path.exists(f):
        missing.append(g)  # not downloaded (e.g. a failed request): skipped and reported
        continue
    used += 1
    with gzip.open(f, "rt") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            a = line.rstrip("\n").split("\t")
            if len(a) < len(hdr):
                continue
            r = dict(zip(hdr, a))
            s = r["Sequence"]
            if not s.isalpha() or not s.isupper() or s in rows or len(s) < min_len:
                continue
            first = lambda x, n: "; ".join([t.strip() for t in x.split(";") if t.strip()][:n])
            if tv == "v1":
                text = f"{first(r['Protein names'], 3)}. Genes: {first(r['Gene names'], 5)}. Organism: {first(r['Organisms'], 3)}"
            else:
                text = f"{first(r['Protein names'], 3)}. Organisms: {first(r['Organisms'], 5)}. Genes: {first(r['Gene names'], 12)}"
            text = text.replace("\t", " ")
            if dedup:
                if text in texts:
                    continue
                texts.add(text)
            rows[s] = (r["Entry"], g, text)
seqs = list(rows)
random.Random(seed).shuffle(seqs)
with open(out + "_strings.txt", "w") as fs, open(out + "_meta.tsv", "w") as fm:
    fm.write("upi\tgene_family\ttext\n")
    for s in seqs:
        fs.write(s + "\n")
        fm.write("\t".join(rows[s]) + "\n")
print(f"{used} genes ({len(missing)} missing: {' '.join(missing[:20])}): {len(seqs)} distinct sequences -> {out}_strings.txt")
