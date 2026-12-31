# EditANN

EditANN is a graph index for **edit-distance-filtered approximate nearest neighbor search**: every
object has a vector and a string, and a query `(q, s_q, tau, k)` asks for the `k` objects nearest to
`q` among those whose string is within Levenshtein distance `tau` of `s_q`. One index serves
previously unseen query strings and every threshold up to a configured maximum `T`; every returned
object satisfies the exact edit-distance predicate.

This repository contains the C++ implementation, the baselines used in the paper, the scripts that
build the eight datasets, and the scripts that run the experiments and compute the numbers reported in
the paper *EditANN: Witness-Guided Graph Search for Edit-Distance-Filtered Vector Retrieval*.

## How it works (short)

- Each object with a long enough string selects `T+1` disjoint substrings of length `ell`, its
  *witnesses*. If the string is within `tau <= T` edits of the query string, at least one witness
  appears unchanged in the query, so the query's own substrings activate every group that can
  contain an answer. Objects with shorter strings are kept in length buckets and verified exactly.
- Witnesses start from the disjoint substrings with the lowest total frequency and are then optimized jointly over a
  vector k-NN scaffold: the objective adds the load of the groups (group size times the number of strings that contain the
  witness) to the sharing of witnesses between nearby vectors and to the number of disconnected parts of each group.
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
                          make_test_dataset, pgvector_bench
  third_party/            hnswlib (vendored), ACORN patch and pgvector setup notes
dataset/                  per-dataset preparation scripts, READMEs and manifests (no data files)
scripts/
  common/                 config.sh (per-dataset settings), run_job.sh (job runner)
  data/                   dataset construction, embeddings, queries and ground truth, index build
  run/                    experiment job scripts, one per experiment of the paper
  report/                 reports as Markdown tables (they only read result files)
paper_results/            results of the paper: values of every table and figure, benchmark CSVs, per-query files
```

## Requirements

- Linux, CMake >= 3.14, a C++17 compiler (the paper used GCC 11.4), OpenMP.
- Python >= 3.10 with `numpy` (the reports use the standard library only); the embedding models need `torch`,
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
`-DEDITANN_PG_DIR=<PostgreSQL prefix>` to build the pgvector client. The scripts use the binaries in
`exp/build` (set `EDITANN_BIN` to use another build directory).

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
| `--init freq`, `--passes` | initial witnesses (lowest total frequency; `fixed` and `random` are ablation variants) and the pass limit of the optimization (`--optimize 0`: none) |
| `--lambda-g`, `--lambda-b`, `--lambda-f`, `--lambda-c` | weights of the objective: compatible sharing, incompatible sharing, group load, connectivity repair (all 1) |
| `--certs 1` / `--use-certs 1` | store / use edit distances on edges |
| `--budget` | search budget `B` (number of expanded objects; `inf` = exhaustive, equal to exact search) |

Search options of the final configuration (`scripts/common/config.sh` gives their values per dataset):

| option | meaning |
|---|---|
| `--count-filter 1` | candidate test: an object with fewer than `T+1-tau` active witness occurrences is rejected without an edit-distance computation |
| `--count-seed rho` | candidate-first order: candidates are expanded before other objects; when the active groups hold at most `rho*B` postings, all candidates are queued at the start (preloading) and the search stops as soon as none of them can enter the answer |
| `--methods editann_ge --entry-k S` | up to `S` additional start vertices from an HNSW over the long objects (`--ge-index`, built by `scripts/data/build_index.sh`) |
| `--nav-dist hnswlib` | queues ordered by the hnswlib distance kernel; answers are re-scored with the shared scorer |

All of them leave `B = inf` exact.

Options of the baselines and controls in the main comparison: `--pf-ef-mult c` and `--pf-ef-min f` run HNSW-PF with
`efSearch = max(c * K_r, f)` in a round of `K_r` candidates, and the method `hnsw_pf_1r` uses a single round;
`--distinct-strings 1` lets identical strings share one threshold test per query (EditANN, HNSW-PF and ED-Pre; same
answers).

Input format: `vectors.fvecs` (fvecs), `strings.txt` (one string per line, UTF-8, compared as Unicode
code points) and a query file whose lines are `<string> <f1> ... <fD>`; see `dataset/README.md`.

## Datasets

`dataset/README.md` describes the eight datasets (two system logs, two protein collections, two DNA
collections and two controls whose strings are unrelated to the vectors), how to download and build
each of them, and how `scripts/data/prepare_queries.sh` generates the queries and the ground truth.

## Reproducing the experiments

All settings of the paper are in `scripts/common/config.sh` (dataset keys `ssh bgl proteingym uniprot
oas gg2 sift gist`): the final EditANN configuration of every dataset and the baseline settings of the
main comparison (the chosen ACORN-gamma, the pgvector test grid, and the methods that ran on the first
300 or 100 test queries because one run would exceed three hours). The job scripts in `scripts/run/`
write one shell job per measurement and run it through `scripts/common/run_job.sh` (job file and log in
`result/jobs/`); set `RUN_JOB_DRYRUN=1` to only write the jobs and submit them with your own scheduler.
In the paper, timing jobs ran one at a time with one query thread on a NUMA node used by nothing else
(`PIN_TIMING="numactl --cpunodebind=0 --membind=0"`), and builds on the other node. Every job script
takes `<key> [stage]`: the dataset key and, where the script has several stages, the stage; the header
of each script lists its stages, grids and outputs.

| paper | job script(s) | results | report |
|---|---|---|---|
| 5.2 main comparison | `run/main.sh`, `run/acorn.sh`, `run/pgvector*.sh` | `result/main/`, `result/acorn/`, `result/pgvector/` | `report/main.py`, `report/work.py`, `report/distinct.py`, `report/preload.py`, `report/acorn.py`, `report/pgvector.py` |
| 5.3 edit operations, tau | `run/query_variation.sh` | `result/edit_ops/`, `result/tau/`, `result/fq_size/` | `report/query_variation.py` |
| 5.3 result size k | `run/k.sh` | `result/k/` | `report/k.py` |
| 5.4 query-time breakdown | `run/main.sh` (part `ead`) | `result/main/` | `report/breakdown.py` |
| 5.5 build time, index size, edge layout | `run/build_cost.sh`, `run/ablation.sh` (stage `layout`) | `result/build_cost/`, `result/ablation/` | `report/build_cost.py`, `report/ablation.py` |
| 5.6 ablations, parameter sweep | `run/ablation.sh`, `run/sweep.sh` | `result/ablation/`, `result/sweep/` | `report/ablation.py`, `report/sweep.py` |

```bash
K=ssh                                                    # one dataset key
scripts/data/prepare_queries.sh $K                       # queries and ground truth
scripts/data/build_index.sh $K                           # EditANN index of the final configuration

# 5.2 main comparison
for p in ea ead pf mh cgk wsc; do scripts/run/main.sh $K $p; done
scripts/run/main.sh $K pfx                               # ssh, sift, gist: HNSW-PF with K_max = 2e5, 3e5
for p in pfv pfe; do scripts/run/main.sh $K $p; done     # HNSW-PF: efSearch = K_r, 2K_r, 4K_r; single round; lower bounds on efSearch
scripts/run/main.sh $K pf1x                              # ssh, sift, gist: single round with K_max = 2e5, 3e5
scripts/run/main.sh $K dd                                # ssh, bgl, sift, gist: ED-Pre and EditANN with one threshold test per distinct string
XB=$(python3 scripts/run/extra_budgets.py $K pf) && [ -n "$XB" ] && XB=$XB scripts/run/main.sh $K pfdn
scripts/run/main.sh $K eaw                               # oas, gg2: EditANN work on the first 300 queries
scripts/run/preload.sh $K                                # per-query P_Q (share of preloaded queries; no search)
scripts/run/acorn.sh $K build                            # ACORN-1 and ACORN-gamma, gamma in GAMMAS (12 80 256)
scripts/run/acorn.sh $K time                             # validation (report/acorn.py chooses gamma)
scripts/run/acorn.sh $K test                             # test: ACORN-1 and ACORN-gamma with gamma = ACG
scripts/run/pgvector_setup.sh                            # build PostgreSQL + pgvector, create a cluster
scripts/run/pgvector.sh start 48GB; scripts/run/pgvector.sh import $K; scripts/run/pgvector.sh stop
scripts/run/pgvector_jobs.sh $K val                      # validation grid (report/pgvector.py proposes a test grid)
scripts/run/pgvector_jobs.sh $K test                     # test grid of the paper (PGT in config.sh)

# 5.3 (edit operations and tau: ssh, uniprot, oas, sift; k: every dataset)
for st in fq op tau; do scripts/run/query_variation.sh $K $st; done
XBUD=50000,100000 scripts/run/query_variation.sh sift op # larger budgets on the SIFT operation sets
for st in gt time pfv pfe; do scripts/run/k.sh $K $st; done
scripts/run/k.sh $K pfx                                  # ssh, sift, gist: HNSW-PF with K_max = 2e5, 3e5

# 5.5 (every dataset; edge layout: uniprot, oas) and 5.6 (ablations: every dataset, Table 4 shows bgl, uniprot, oas, sift; sweep: oas, sift)
scripts/run/build_cost.sh $K                             # build time and index size of every method
scripts/run/ablation.sh $K layout                        # K in uniprot, oas
for st in build time; do scripts/run/ablation.sh $K $st; done   # with XBUD=50000,100000 for bgl
scripts/run/sweep.sh $K build; scripts/run/sweep.sh $K time      # K in oas, sift
```

Each benchmark CSV comes with a `.build.txt` manifest (index and query parameters, build statistics)
and, for timing runs, a per-query file in `pq/`. Recall is averaged over the queries with nonempty
`F_Q`, and the paper reports QPS over the same queries: `report/nonempty.py` recomputes QPS and mean
latency from the per-query files into `result/nonempty/`, which the timing reports read (set
`EDITANN_RESULTS=result` for QPS over all queries). A baseline that ran on the first 300 or 100 test
queries is compared with EditANN on the same queries. In the main comparison and in the study of k, HNSW-PF is
the fastest of its efSearch settings at each recall (parts `pf`, `pfx`, `pfdn`, `pfv`, `pfe`, `pf1x`; stages `time`,
`pfv`, `pfe`, `pfx` of `run/k.sh`); the studies of edit operations and tau use efSearch = K_r. The reports write to `result/reports/`:

```bash
python3 scripts/report/nonempty.py             # QPS over the queries with nonempty F_Q
python3 scripts/report/main.py                 # speed-up table
python3 scripts/report/work.py                 # work per query at recall 0.95
python3 scripts/report/distinct.py             # one threshold test per distinct string: EditANN vs. ED-Pre
python3 scripts/report/preload.py              # share of preloaded queries
python3 scripts/report/acorn.py; python3 scripts/report/pgvector.py
python3 scripts/report/query_variation.py --mode op; python3 scripts/report/query_variation.py --mode tau
python3 scripts/report/k.py; python3 scripts/report/breakdown.py; python3 scripts/report/build_cost.py
python3 scripts/report/ablation.py; python3 scripts/report/sweep.py
```

## Results of the paper

`paper_results/` holds the measurements of the paper: the values of every table and figure (`tables/`), all measured
settings (`points/`), the benchmark CSVs with their manifests (`runs/`) and the per-query latencies of the main comparison
(`per_query/`). `paper_results/README.md` maps each table and figure to its files, and

```bash
python3 scripts/report/check_results.py
```

recomputes the QPS of the main comparison from the per-query files, and the speed-ups of Section 5.2, Table 3 and Table 4
from the benchmark CSVs.

## Correctness checks

- `editann_tests` checks the edit-distance kernels against an independent naive oracle, the witness
  coverage and backbone invariants, certificate soundness, and that the search with `B = inf` returns
  exactly the result of exact search (ids, scores and tie order).
- `generate_groundtruth --check-oracle N` recomputes the first `N` queries with the naive oracle, and
  `editann_bench --gt` stops unless the first `--gt-check` lines equal an exact scan.
- Every method's answers are verified against the dataset strings; the `invalid` column counts
  returned objects with edit distance above `tau` and is 0 in all reported runs.
