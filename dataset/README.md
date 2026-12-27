# Datasets

Data files are not part of the repository. This directory holds, for each of the eight datasets of
the paper, the scripts and manifests needed to rebuild it. Every command below runs from the
repository root.

| key (`scripts/common/config.sh`) | directory | objects | string | vector | metric |
|---|---|---|---|---|---|
| `ssh` | `loghub_ssh_dn600k` | 600,000 OpenSSH log lines | log message | MiniLM embedding of the surrounding messages | cosine |
| `bgl` | `loghub_bgl_dn1m` | 1,000,000 BlueGene/L log lines | log message | MiniLM embedding of the surrounding messages | cosine |
| `proteingym` | `proteingym` | 533,882 protein variants | amino-acid sequence | ESM-2 embedding of the sequence | cosine |
| `uniprot` | `uniparc_ecoli_1m` | 999,016 E. coli proteins | amino-acid sequence | MiniLM embedding of the annotation text | cosine |
| `oas` | `oas_turner_1m` | 1,000,000 antibody heavy chains | nucleotide sequence | DNABERT-2 embedding of the sequence | cosine |
| `gg2` | `gg2_v4l150_1m` | 1,000,000 16S rRNA V4 sequences | nucleotide sequence (150 bp) | DNABERT-2 embedding of the sequence | cosine |
| `sift` | `sift1m_bgl_random` | 1,000,000 | random BGL log message | SIFT1M vector | L2 |
| `gist` | `gist1m_bgl_random` | 1,000,000 | random BGL log message | GIST1M vector | L2 |

## File layout of a dataset directory

| file | content |
|---|---|
| `vectors.fvecs` | database vectors (fvecs: per vector an int32 dimension followed by float32 values) |
| `strings.txt` | one string per line, line i belongs to vector i; strings are compared as Unicode code points |
| `record_ids.txt` | identifier of each object in its source |
| `heldout_*` | held-out pool (strings, vectors, ids) that is never part of the database; used to build queries |
| `query_<split>_<set>.txt` | one query per line: `<string> <f1> ... <fD>` (the last D tokens are the vector) |
| `source_ids_<split>_<set>.txt` | per query, the database object it was derived from (excluded from every answer), or -1 |
| `query_meta_<split>_<set>.csv` | per query: source, injected edits, operations, true edit distance to the source |
| `groundtruth_<split>_<set>_tau<t>.txt` | exact answer ids of each query (k = 10, ties by id); an empty line means no feasible object |

Splits: `val` (parameter selection of EditANN and the baselines) and `test` (all reported numbers), 1000 queries each.

## Steps

1. **Raw data, strings and vectors**: follow the README in the dataset's directory (one per dataset).
   The log datasets and the SIFT/GIST pairings share the Loghub preprocessing described in
   `loghub_ssh_dn600k/README.md` and `loghub_bgl_dn1m/README.md`.
2. **Queries and ground truth**: `scripts/data/prepare_queries.sh <key>`. It generates the val/test queries
   (test query set `CLS` and validation query set `VCLS` of `scripts/common/config.sh`) with fixed seeds, the
   re-embedded queries (ProteinGym, OAS, GG2), the test queries of SIFT and GIST with the official query vectors,
   the edit-operation query sets (SSH, UniParc, OAS, SIFT), and the ground truth for every tau used in the
   paper. Running it on the same strings and vectors reproduces the paper's query files byte for byte.
3. **Index**: `scripts/data/build_index.sh <key>` builds the EditANN index with the final configuration.

## Python environments

- `scripts/data/embed_texts.py` (MiniLM) and `dataset/proteingym/embed.py` (ESM-2): Python 3.10+, `torch`
  (CPU is enough), `sentence-transformers`, `transformers`, `numpy`. The paper used torch 2.15.0+cpu,
  sentence-transformers 6.3.0 and transformers 5.24.1.
- `dataset/oas_turner_1m/embed.py` and `dataset/gg2_v4l150_1m/embed.py` (DNABERT-2): a separate
  environment with `transformers==4.46.3`, `torch` (CPU) and `einops`; pass its interpreter as
  `EMBED_PYTHON` to `scripts/data/prepare_queries.sh` so that the noise queries are re-embedded with it.
- Every embedding run writes a `.json` next to its `.fvecs` with the model, its revision, pooling and
  software versions; the manifests of the paper's runs are kept in the dataset directories.

## Licenses of the sources

Loghub (research and academic use), ProteinGym (MIT), UniProt/UniParc (CC BY 4.0), Observed Antibody
Space (CC BY 4.0), Greengenes2 (see its `00LICENSE`), SIFT1M/GIST1M (INRIA TEXMEX corpus). Please cite
the sources (listed in each README) when using the data.
