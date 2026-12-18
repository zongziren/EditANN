# GG2 (`gg2_v4l150_1m`)

1,000,000 distinct 16S rRNA V4 amplicon sequence variants of length 150 from Greengenes2 (release
2022.10), plus a held-out pool of 2000. String = nucleotide sequence (ACGT); vector = DNABERT-2
embedding of the sequence (768 dimensions, cosine), so vector and string are correlated.

Source: Greengenes2 (McDonald et al., Nature Biotechnology 2024), https://ftp.microbio.me/greengenes_release/2022.10/
(license in `00LICENSE` of the release).

```bash
mkdir -p dataset/genomic_raw/gg2
curl -sSL -o dataset/genomic_raw/gg2/2022.10.seqs.fna.gz https://ftp.microbio.me/greengenes_release/2022.10/2022.10.seqs.fna.gz
curl -sSL -o dataset/genomic_raw/gg2/00LICENSE https://ftp.microbio.me/greengenes_release/2022.10/00LICENSE
python3 -I scripts/data/extract_genomic.py gg2 --out dataset/genomic_survey --seed 1
#   upper-case; sequences with a character outside ACGT dropped; exact duplicates removed; shuffled (seed 1)
python3 dataset/gg2_v4l150_1m/prepare.py          # length-150 sequences: first 1,000,000 = database, next 2,000 = held-out pool
<dnabert2-env>/bin/python dataset/gg2_v4l150_1m/embed.py --in dataset/gg2_v4l150_1m/strings.txt \
  --out dataset/gg2_v4l150_1m/vectors.fvecs --procs 4 --threads 8
<dnabert2-env>/bin/python dataset/gg2_v4l150_1m/embed.py --in dataset/gg2_v4l150_1m/heldout_strings.txt \
  --out dataset/gg2_v4l150_1m/heldout_vectors.fvecs --procs 4 --threads 8
EMBED_PYTHON=<dnabert2-env>/bin/python scripts/data/prepare_queries.sh gg2
```

`embed.py` (identical to `scripts/data/embed_dnabert2.py`): model `zhihan1996/DNABERT-2-117M`, revision
7bce263b15377fc15361f52cfab88f8b586abda0, mean of the last hidden layer over the sequence tokens,
L2-normalized; needs transformers 4.x (4.46.3 in the paper). Noise queries: e ~ U{1..12} edits with
insertion/deletion/substitution weights 0.1/0.1/0.8; their vectors are re-embedded from the edited
string (query class `noise_reembed`).
