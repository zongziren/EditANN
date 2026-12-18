# EditANN

EditANN is a graph index for **edit-distance-filtered approximate nearest neighbor search**: every
object has a vector and a string, and a query `(q, s_q, tau, k)` asks for the `k` objects nearest to
`q` among those whose string is within Levenshtein distance `tau` of `s_q`. One index serves
previously unseen query strings and every threshold up to a configured maximum `T`; every returned
object satisfies the exact edit-distance predicate.

This repository contains the C++ implementation, the baselines used in the paper, the scripts that
build the eight datasets, and the scripts that run the experiments and produce the tables and figures
of the paper *EditANN: Witness-Guided Graph Search for Edit-Distance-Filtered Vector Retrieval*.

## How it works (short)

- Each object with a long enough string selects `T+1` disjoint substrings of length `ell`, its
  *witnesses*. If the string is within `tau <= T` edits of the query string, at least one witness
  appears unchanged in the query, so the query's own substrings activate every group that can
  contain an answer. Objects with shorter strings are kept in length buckets and verified exactly.
- Witnesses are chosen jointly over a vector k-NN scaffold so that nearby vectors with similar
  strings share groups, while large and fragmented groups are penalized.
- Each witness group gets a connected backbone plus vector navigation edges; edges shared by several
  groups are stored once with their group labels. A query searches the union of its active groups
  from their entry vertices, may pass through objects that fail the predicate, and admits an object
  only after an exact edit-distance check. Edit distances stored on edges give lower/upper bounds that
  often settle the check without a dynamic program.

## Repository layout

```
exp/                      C++17 implementation (CMake project)
  include/, src/          index (witness.cpp, graph.cpp, index.cpp), search (query.cpp), edit distance,
                          baselines (hnsw_pf.cpp, ed_pre.cpp, lsh_bl.cpp, acorn_bl.cpp), evaluation
  src/apps/               editann_bench (build, query, evaluate), generate_groundtruth, editann_tests,
                          make_test_dataset, pgvector_bench, diagnostics
  third_party/            hnswlib (vendored), ACORN patch and pgvector setup notes
dataset/                  per-dataset preparation scripts, READMEs and manifests (no data files)
scripts/
  common/                 config.sh (per-dataset settings), run_job.sh (job runner), build_at_commit.sh
  data/                   dataset construction, embeddings, queries and ground truth, index build
  run/                    experiment job scripts, one per experiment of the paper
  report/                 reports, paper tables and figures (they only read result files)
```

## Requirements

- Linux, CMake >= 3.14, a C++17 compiler (the paper used GCC 11.4), OpenMP.
- Python >= 3.10 with `numpy` and `matplotlib` for the reports; the embedding models need `torch`,
  `transformers` and `sentence-transformers` (see `dataset/README.md`).
- Optional baselines: ACORN (`exp/third_party/acorn_patches/README.md`) and PostgreSQL 18 with
  pgvector 0.8.7 (`exp/third_party/pgvector_setup/README.md`).

## Build and test

```bash
cmake -B exp/build -S exp -DCMAKE_BUILD_TYPE=Release
cmake --build exp/build -j
./exp/build/editann_tests          # must end with "0 failures"
```

Add `-DEDITANN_ACORN_DIR=<patched ACORN tree>` to enable the ACORN baselines and
`-DEDITANN_PG_DIR=<PostgreSQL prefix>` to build the pgvector client. `scripts/common/build_at_commit.sh [commit]`
builds a given commit into `exp/build_commits/<sha>/` (with both options when the dependencies are
found) and runs the tests; the experiment scripts use it so that every result can be traced to a commit.

## Quick start

A synthetic dataset and a small evaluation:

```bash
./exp/build/make_test_dataset --out /tmp/toy --n 20000 --nq 200 --dim 32 --tau 2 --k 10 --metric l2
./exp/build/editann_bench --dataset /tmp/toy --tau 2 --k 10 --metric l2 --T 2 --ell 4 --R 20 --certs 1 \
    --methods editann,exact,ed_pre --budget 50,200,1000,inf --use-certs 1 --threads 8 --out /tmp/toy.csv
```

`editann_bench` builds the index (or loads it with `--load-index`, saves it with `--save-index`),
computes or reads the ground truth (`--gt`), runs every method over its parameter grid and prints
recall, invalid answers (always 0), QPS and work counters; `--out` appends the rows to a CSV and
`--manifest` writes the build parameters. The full option list is at the top of
`exp/src/apps/editann_bench.cpp`. Main index parameters:

| option | meaning |
|---|---|
| `--T` | largest edit threshold served by the graph (each long object selects `T+1` witnesses) |
| `--ell` | witness length; strings shorter than `(T+1)*ell` go to the exact short-string path |
| `--R`, `--alpha` | navigation edges per vertex and group, and the pruning factor |
| `--knn`, `--knn-method hnsw` | size and construction of the vector scaffold |
| `--certs 1` / `--use-certs 1` | store / use edit distances on edges |
| `--budget` | search budget `B` (number of expanded objects; `inf` = exhaustive, equal to exact search) |

Input format: `vectors.fvecs` (fvecs), `strings.txt` (one string per line, UTF-8, compared as Unicode
code points) and a query file whose lines are `<string> <f1> ... <fD>`; see `dataset/README.md`.

## Datasets

`dataset/README.md` describes the eight datasets (two system logs, two protein collections, two DNA
collections and two controls whose strings are unrelated to the vectors), how to download and build
each of them, and how `scripts/data/prepare_queries.sh` generates the queries and the ground truth.

## Reproducing the experiments

All settings of the paper are in `scripts/common/config.sh` (dataset keys `ssh bgl proteingym uniprot
oas gg2 sift gist`). The job scripts in `scripts/run/` write one shell job per measurement and run it
through `scripts/common/run_job.sh` (job file and log in `result/jobs/`); set `RUN_JOB_DRYRUN=1` to
only write the jobs and submit them with your own scheduler. In the paper, timing jobs ran one at a
time with one query thread on a NUMA node used by nothing else
(`PIN_TIMING="numactl --cpunodebind=0 --membind=0"`), and builds on the other node. Every job script
takes `<commit> <prefix> <key> [stage]`: the commit to build (e.g. `HEAD`), a job-name prefix, the
dataset key and, where the script has several stages, the stage; the header of each script lists its
stages, grids and outputs.

| paper | job script(s) | results | report |
|---|---|---|---|
| 5.2 main comparison | `run/main.sh`, `run/acorn.sh`, `run/pgvector*.sh` | `result/main/`, `result/acorn/`, `result/pgvector/` | `report/main.py`, `report/acorn.py`, `report/pgvector.py` |
| 5.3 edit operations, tau | `run/query_variation.sh` | `result/edit_ops/`, `result/tau/`, `result/fq_size/` | `report/query_variation.py` |
| 5.3 result size k | `run/k.sh` | `result/k/` | `report/k.py` |
| 5.4 query-time breakdown | `run/main.sh` (stage `ead`) | `result/main/` | `report/breakdown.py` |
| 5.5 build time and index size | `run/build_cost.sh` | `result/build_cost/` | `report/build_cost.py` |
| 5.6 ablations, parameter sweep | `run/ablation.sh`, `run/sweep.sh` | `result/ablation/`, `result/sweep/` | `report/ablation.py`, `report/sweep.py` |
| all tables and figures | | `result/reports/` | `report/paper_tables.py` -> `result/paper/` |

```bash
K=ssh                                                    # one dataset key
scripts/data/prepare_queries.sh $K                       # queries and ground truth
scripts/data/build_index.sh $K                           # EditANN index of the final configuration

# 5.2 main comparison
for st in ea ead pf mh cgk; do scripts/run/main.sh HEAD main $K $st; done
scripts/run/main.sh HEAD main $K pfx                     # ssh, sift, gist: HNSW-PF with K_max = 2e5, 3e5
GAMMAS="12 80 256" scripts/run/acorn.sh HEAD acorn $K build   # 256 was built on ssh, bgl, gg2, gist
scripts/run/acorn.sh HEAD acorn $K time; scripts/run/acorn.sh HEAD acorn $K test
scripts/run/pgvector_setup.sh                            # build PostgreSQL + pgvector, create a cluster
scripts/run/pgvector.sh start 48GB; scripts/run/pgvector.sh import $K; scripts/run/pgvector.sh stop
scripts/run/pgvector_jobs.sh HEAD pg $K val; scripts/run/pgvector_jobs.sh HEAD pg $K test

# 5.3 (edit operations and tau: ssh, uniprot, oas, sift; k: every dataset)
for st in fq op tau; do scripts/run/query_variation.sh HEAD qv $K $st; done
XBUD=50000,100000 scripts/run/query_variation.sh HEAD qv sift op   # (and tau) larger budgets on SIFT
scripts/run/k.sh HEAD k $K gt; scripts/run/k.sh HEAD k $K time

# 5.5 and 5.6 (ablations and sweep: ssh, uniprot, oas, sift)
scripts/run/build_cost.sh HEAD cost $K                   # build time and index size of every method
for st in build time layout; do scripts/run/ablation.sh HEAD abl $K $st; done
scripts/run/sweep.sh HEAD sweep $K build; scripts/run/sweep.sh HEAD sweep $K time
```

Each benchmark CSV comes with a `.build.txt` manifest (parameters, build statistics, binary and commit)
and a per-query file in `pq/`. The reports read these files and write to `result/reports/`; the
paper tables and figures are built from the reports:

```bash
python3 scripts/report/main.py                 # main figure and speed-up summary
python3 scripts/report/acorn.py; python3 scripts/report/pgvector.py
python3 scripts/report/query_variation.py --mode op; python3 scripts/report/query_variation.py --mode tau
python3 scripts/report/k.py; python3 scripts/report/breakdown.py; python3 scripts/report/build_cost.py
python3 scripts/report/ablation.py; python3 scripts/report/sweep.py
python3 scripts/report/paper_tables.py         # LaTeX tables, figures and facts.md in result/paper/
```

## Correctness checks

- `editann_tests` checks the edit-distance kernels against an independent naive oracle, the witness
  coverage and backbone invariants, certificate soundness, and that the search with `B = inf` returns
  exactly the result of exact search (ids, scores and tie order).
- `generate_groundtruth --check-oracle N` recomputes the first `N` queries with the naive oracle.
- Every method's answers are verified against the dataset strings; the `invalid` column counts
  returned objects with edit distance above `tau` and is 0 in all reported runs.
