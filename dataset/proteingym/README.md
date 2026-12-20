# ProteinGym (`proteingym`)

533,882 protein variants from the deep mutational scanning (DMS) substitution assays of ProteinGym
v1.3, plus a held-out pool of 2000. Object = one variant; string = its amino-acid sequence
(`mutated_sequence`); vector = ESM-2 embedding of the sequence (480 dimensions, cosine), so vector and
string are correlated. Equal sequences (the same variant in two assays) are one record; at most 5000
distinct variants per assay (seeded shuffle per assay).

Source: ProteinGym (Notin et al., NeurIPS 2023 Datasets and Benchmarks), release v1.3, Zenodo record
15293562 (https://doi.org/10.5281/zenodo.15293562), MIT license. Cite ProteinGym and the original DMS
studies (listed in `DMS_substitutions.csv`).

| file (in `dataset/proteingym/raw/`) | bytes | md5 |
|---|---|---|
| DMS_ProteinGym_substitutions.zip | 43021128 | ca1a4d46941ef33cc972245347118c7d |
| DMS_substitutions.csv | 208734 | c434631737013fceb56efc98056151e0 |

```bash
mkdir -p dataset/proteingym/raw
for f in DMS_ProteinGym_substitutions.zip DMS_substitutions.csv; do
  curl -L -A research-data-client/1.0 -o dataset/proteingym/raw/$f "https://zenodo.org/records/15293562/files/$f?download=1"
done
python3 dataset/proteingym/prepare.py --cap 5000 --n-heldout 2000 --seed 1
#   -> strings.txt, record_ids.txt (<DMS_id>:<mutant>), heldout_strings.txt, heldout_record_ids.txt, prepare.json
python3 dataset/proteingym/embed.py --in dataset/proteingym/strings.txt --out dataset/proteingym/vectors.fvecs --procs 4 --threads 8
python3 dataset/proteingym/embed.py --in dataset/proteingym/heldout_strings.txt --out dataset/proteingym/heldout_vectors.fvecs --procs 4 --threads 8
scripts/data/prepare_queries.sh proteingym
```

Embedding: `biohub/esm2_t12_35M_UR50D` (MIT; formerly `facebook/esm2_t12_35M_UR50D`), revision 6fbf070e65b0b7291e7bbcd451118c216cff79d8, mean
of the last hidden layer over the residue tokens, L2-normalized; sequences longer than 1022 residues
are embedded from their first 1022 residues (the string stays complete). The paper used torch
2.15.0+cpu and transformers 5.24.1. Queries: a database sequence with e ~ U{0..3} random edits; their vectors are re-embedded from the
edited string (query set `noise_reembed`).

Counts (`prepare.json`): 217 assays, 2,465,767 rows, 2,340,014 distinct sequences, 535,882 selected;
length min 37 / median 352 / p99 3033 / max 3423.
