# Results of the paper

Measurements behind the tables, figures and numbers of Section 5, as written by `editann_bench`, `pgvector_bench` and the
report scripts; no value is edited by hand.

| directory | content |
|---|---|
| `tables/` | the values of each table, figure and paragraph |
| `points/` | every measured setting behind them (one row per search parameter); column `source` names the file in `runs/` |
| `runs/` | the benchmark CSVs and `.build.txt` manifests (index and query parameters, build statistics), named as the job scripts in `scripts/run/` name them |
| `per_query/main/` | latency, recall and number of legal answers of each query of the main comparison (gzip) |

| paper | values | measured settings | runs |
|---|---|---|---|
| Table 1 | `tables/table1_datasets.csv` | | `runs/main/*_ea.csv` |
| Figure 4, speed-ups of Section 5.2 | `tables/sec5.2_speedups.csv` | `points/fig4_main_points.csv` | `runs/main/` |
| Table 2 | `tables/table2_work.csv` | `points/fig4_main_points.csv` | `runs/main/` |
| Table 3 | `tables/table3_k.csv` | `points/table3_k_points.csv` | `runs/k/`, k = 10: `runs/main/` |
| Figure 5 | `tables/fig5_tau.csv` | `points/fig5_tau_points.csv` | `runs/tau/` |
| Section 5.3, edit operations | `tables/sec5.3_edit_operations.csv` | `points/sec5.3_edit_operations_points.csv` | `runs/edit_ops/`, `runs/edit_ops_large/` |
| Figure 6(a) | `tables/fig6a_breakdown.csv` | | `runs/main/*_ead.csv` |
| Figure 6(b), (c) | `tables/fig6bc_build_time_and_size.csv` | | `runs/build_cost/`, `runs/acorn/`, `runs/pgvector/` |
| Section 5.5, shared edges | `tables/sec5.5_shared_edge_layout.csv` | | `runs/ablation/*_layout_*.csv` |
| Table 4 | `tables/table4_ablation.csv` | `points/table4_ablation_points.csv` | `runs/ablation/` |
| Section 5.6, parameters | `tables/sec5.6_parameters.csv` | `points/sec5.6_parameters_points.csv` | `runs/sweep/` |

`runs/preload/` has the postings of the active groups per query (share of preloaded queries), `runs/fq_size/` the size of
`F_Q` per query, and `runs/acorn/` and `runs/pgvector/` the validation runs that chose their settings. `runs/ablation/`
covers the datasets of Table 4 and the backbone-only graph on SSH quoted in the text.

## Definitions

- `recall` and `qps` are over the test queries with nonempty `F_Q` (`queries` minus `empty_fq`); `qps_all` in `runs/` and
  `qps_all_queries` in `points/` are over all test queries. `invalid` counts returned objects beyond the threshold.
- QPS at a target recall is read from the Pareto frontier of the measured settings, interpolating log QPS linearly in
  recall (`scripts/report/curves.py`); `n/r`: the recall is not reached.
- EditANN runs at 31 budgets `B` from 1 to 20000 in the main comparison, the same on every dataset, and at 23 budgets in the
  other studies (plus 50000 and 100000 where stated in `scripts/run/`). Figure 4 draws the frontier settings with recall of
  at least 0.6.
- The main comparison has one warm-up pass and three measured passes, the other studies one of each. The files `*_ead.csv`
  have detailed timers, `*_eaw.csv` the work counters on the first 300 queries.
- `build_peak_rss_gb` of EditANN is the peak when its index is finished, before the HNSW of the additional start vertices is
  built.
- Methods that ran on the first 300 or 100 test queries are compared with `*_eaq300.csv` / `*_eaq100.csv`, EditANN on the
  same queries.
- The runs come from the development version of the code (`version` = `editann 2.1.0`); the release (`editann 1.0.0`) has the
  same algorithms. `load=df` in a manifest is the group load `f_g * n_g` of the paper, the only one in the
  release.

## Check

```bash
python3 scripts/report/check_results.py
```

recomputes recall and QPS of the main comparison from the per-query files, and the speed-ups of Section 5.2, Table 3 and
Table 4 from `runs/`. The reports also run on these files, for example
`EDITANN_RESULTS=paper_results/runs python3 scripts/report/main.py`.
