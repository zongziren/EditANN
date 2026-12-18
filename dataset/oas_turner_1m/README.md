# OAS (`oas_turner_1m`)

1,000,000 distinct antibody heavy-chain nucleotide sequences (ACGT, length 154-436, median 369) of the
study Turner_2021 in the Observed Antibody Space, plus a held-out pool of 2000. String = nucleotide
sequence (`sequence_alignment` of productive rows); vector = DNABERT-2 embedding of the sequence
(768 dimensions, cosine), so vector and string are correlated.

Source: Observed Antibody Space (Olsen et al., Protein Science 2022; https://opig.stats.ox.ac.uk/webapps/oas/),
unpaired data units of Turner et al., Nature 2021; CC BY 4.0. The 25 files are listed in
`Turner_2021_files.txt` with their checksums in `Turner_2021_SHA256SUMS.txt`.

```bash
R=dataset/genomic_raw/oas/Turner_2021; mkdir -p $R
xargs -P 6 -I{} curl -sSL --retry 5 -o $R/{} https://opig.stats.ox.ac.uk/webapps/ngsdb/unpaired/Turner_2021/csv/{} \
  < dataset/oas_turner_1m/Turner_2021_files.txt
(cd $R && sha256sum -c ../../../oas_turner_1m/Turner_2021_SHA256SUMS.txt)
python3 -I scripts/data/extract_genomic.py oas --study Turner_2021 --name oas_turner --out dataset/genomic_survey --seed 1
#   productive rows, upper-case, sequences with a character outside ACGT dropped, exact duplicates removed, shuffled (seed 1)
python3 dataset/oas_turner_1m/prepare.py          # first 1,000,000 = database, next 2,000 = held-out pool
<dnabert2-env>/bin/python dataset/oas_turner_1m/embed.py --in dataset/oas_turner_1m/strings.txt \
  --out dataset/oas_turner_1m/vectors.fvecs --procs 4 --threads 8
<dnabert2-env>/bin/python dataset/oas_turner_1m/embed.py --in dataset/oas_turner_1m/heldout_strings.txt \
  --out dataset/oas_turner_1m/heldout_vectors.fvecs --procs 4 --threads 8
EMBED_PYTHON=<dnabert2-env>/bin/python scripts/data/prepare_queries.sh oas
```

`embed.py` (identical to `scripts/data/embed_dnabert2.py`): model `zhihan1996/DNABERT-2-117M`, revision
7bce263b15377fc15361f52cfab88f8b586abda0, plain PyTorch attention, mean of the last hidden layer over
the sequence tokens, L2-normalized; needs transformers 4.x (4.46.3 in the paper). Noise queries:
e ~ U{1..8} edits with insertion/deletion/substitution weights 0.1/0.1/0.8; their vectors are
re-embedded from the edited string (query class `noise_reembed`).
