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
scripts/                  data preparation, experiment job scripts (phase6_*), reports, paper tables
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
`-DEDITANN_PG_DIR=<PostgreSQL prefix>` to build the pgvector client. `scripts/build_at_commit.sh [commit]`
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
each of them, and how `scripts/prepare_queries.sh` generates the queries and the ground truth.

## Reproducing the experiments

All settings of the paper are in `scripts/phase6_cfg.sh` (dataset keys `ssh bgl proteingym uniprot oas
gg2 sift gist`). The job scripts write one shell job per measurement and run it through
`scripts/run_job.sh` (log in `result/jobs/`); set `RUN_JOB_DRYRUN=1` to only write the jobs and submit
them with your own scheduler. In the paper, timing jobs ran one at a time with one query thread on a NUMA
node used by nothing else (`PIN_TIMING="numactl --cpunodebind=0 --membind=0"`), and builds on the other
node. The arguments `<commit> <prefix>` are the commit to build (e.g. `HEAD`) and a job-name prefix.

```bash
K=ssh                                                  # one dataset key
scripts/prepare_queries.sh $K                          # queries and ground truth
scripts/build_index.sh $K                              # EditANN index of the final configuration

# Section 5.2, main comparison (result/phase6/p2/)
for part in ea ead pf mh cgk; do scripts/phase6_p2_jobs.sh HEAD p2 $K $part; done
scripts/phase6_p2_jobs.sh HEAD p2 $K pfx               # ssh, sift, gist: HNSW-PF with K_max = 2e5, 3e5
GAMMAS="12 80 256" scripts/phase6_acorn.sh HEAD ac $K build   # 256 was built on ssh, bgl, gg2, gist
scripts/phase6_acorn.sh HEAD ac $K time; scripts/phase6_acorn.sh HEAD ac $K test
scripts/phase6_pg_setup.sh                             # pgvector: build PostgreSQL + pgvector, create a cluster
scripts/phase6_pg.sh start 48GB; scripts/phase6_pg.sh import $K; scripts/phase6_pg.sh stop
scripts/phase6_pg_jobs.sh HEAD pg $K val; scripts/phase6_pg_jobs.sh HEAD pg $K test

# Section 5.3 (ssh, uniprot, oas, sift for tau and edit operations; every dataset for k)
scripts/phase6_s53_jobs.sh HEAD s53 $K fq; scripts/phase6_s53_jobs.sh HEAD s53 $K op; scripts/phase6_s53_jobs.sh HEAD s53 $K tau
XBUD=50000,100000 scripts/phase6_s53_jobs.sh HEAD s53 sift op   # (and tau) larger budgets on SIFT
scripts/phase6_k_jobs.sh HEAD k $K gt; scripts/phase6_k_jobs.sh HEAD k $K time

# Sections 5.4 to 5.6 (the breakdown uses the 'ead' part above)
scripts/phase6_s55_jobs.sh HEAD s55 $K                 # build time and index size of every method
scripts/phase6_s56_jobs.sh HEAD s56 $K build; scripts/phase6_s56_jobs.sh HEAD s56 $K time; scripts/phase6_s56_jobs.sh HEAD s56 $K layout
scripts/phase6_sweep_jobs.sh HEAD sw $K build; scripts/phase6_sweep_jobs.sh HEAD sw $K time
```

The ablation and sweep scripts run on `ssh uniprot oas sift`; the header of every job script lists
its stages, grids and outputs. Each benchmark CSV comes with a `.build.txt` manifest (parameters,
build statistics, binary and commit) and a per-query file in `pq/`.

Reports and paper tables (they only read the result files):

```bash
python3 scripts/phase6_p2_report.py            # main figure and speed-up summary
python3 scripts/phase6_acorn_report.py; python3 scripts/phase6_pg_report.py
python3 scripts/phase6_s53_report.py --mode op; python3 scripts/phase6_s53_report.py --mode tau --out result/phase6/s3/tau
python3 scripts/phase6_k_report.py; python3 scripts/phase6_s54_report.py; python3 scripts/phase6_s55_report.py
python3 scripts/phase6_s56_report.py; python3 scripts/phase6_sweep_report.py
PYTHONPATH=scripts python3 scripts/paper_tables.py   # LaTeX tables, figures and facts.md in result/paper/
```

## Correctness checks

- `editann_tests` checks the edit-distance kernels against an independent naive oracle, the witness
  coverage and backbone invariants, certificate soundness, and that the search with `B = inf` returns
  exactly the result of exact search (ids, scores and tie order).
- `generate_groundtruth --check-oracle N` recomputes the first `N` queries with the naive oracle.
- Every method's answers are verified against the dataset strings; the `invalid` column counts
  returned objects with edit distance above `tau` and is 0 in all reported runs.
