#!/usr/bin/env bash
# pgvector baseline (Section 5.2): pgvector timing jobs (timing queue, node 0; the server is started inside the job, so it is
# bound to node 0, with shared_buffers SB (default 48GB); table, TOAST table and HNSW index are loaded with
# pg_prewarm before timing; the server is stopped at the end of the job).
# Every job holds the cluster lock ~/opt/pgrun/cluster.lock (flock), as the import jobs do, so a node-0 timing
# job and a node-1 import job never use the cluster at the same time.
#   val   first MQ (default 300) val queries of the selected (class, tau); ef_search EF x max_scan_tuples MST
#         grid; warmup 0, repeats 1. Output result/pgvector/<key>_val<VSFX>_<cls>_tau<t>.csv (VSFX default empty;
#         a second val grid uses e.g. VSFX=2).
#   test  (main comparison) test queries of both classes at the selected tau (first MQ, default 1000); warmup 1, repeats 3.
#         Output result/main/<key>_test_<cls>_tau<t>_pg.csv (+ per-query file in pq/).
# Defaults: EF=40, MST=1000,3000,10000,30000,100000,300000,1000000 (iterative scan, relaxed order); every EF x MST
# combination is one configuration. CONFIGS=<ef>x<mst>,.. replaces the cross product by an explicit list.
# Usage: [EF=..] [MST=..] [CONFIGS=..] [MQ=..] [VSFX=..] [SB=48GB] scripts/run/pgvector_jobs.sh <pgvector_bench commit> <order prefix> <key> <val|test>
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
commit=$1; pre=$2; key=$3; stage=$4
cfg "$key"
EF=${EF:-40}; MST=${MST:-1000,3000,10000,30000,100000,300000,1000000}; SB=${SB:-48GB}; VSFX=${VSFX:-}
grid="--ef $EF --max-scan-tuples $MST"; [ -n "${CONFIGS:-}" ] && grid="--configs $CONFIGS"
cls=${CLS%% *}
t=t_$key
conn="host=$HOME/opt/pgrun port=55432 dbname=editann"
head="B=\$(scripts/common/build_at_commit.sh $commit)
[ -x \$B/pgvector_bench ] || { echo \"pgvector_bench missing in \$B\" >&2; exit 1; }
mkdir -p $HOME/opt/pgrun; exec 9> $HOME/opt/pgrun/cluster.lock; flock 9
scripts/run/pgvector.sh start $SB
trap 'scripts/run/pgvector.sh stop' EXIT
$HOME/opt/pg18/bin/psql -h $HOME/opt/pgrun -p 55432 -d editann -X -q -tA -c \"SELECT pg_prewarm('$t'), pg_prewarm('${t}_hnsw')\" \\
  -c \"SELECT pg_prewarm(reltoastrelid::regclass) FROM pg_class WHERE relname = '$t' AND reltoastrelid <> 0\""
run() {  # <class> <split> <max queries> <warmup> <repeats> <out> <tag> [extra]
  echo "\$B/pgvector_bench --dataset dataset/$D --metric $M --queries dataset/$D/query_$2_$1.txt \\
  --source-ids dataset/$D/source_ids_$2_$1.txt --gt dataset/$D/groundtruth_$2_$1_tau$TAU.txt --tau $TAU --k 10 \\
  --table $t --conninfo '$conn' $grid --max-queries $3 --warmup $4 --repeats $5 \\
  --tag $7 --out $6.tmp ${8:-}
mv $6.tmp $6"
}
if [ $stage = val ]; then
  MQ=${MQ:-300}
  out=result/pgvector/${key}_val${VSFX}_${cls}_tau$TAU.csv
  scripts/common/run_job.sh timing "${pre}_pgval${VSFX}_${key}" > /dev/null <<EOT
[ -s $out ] && { echo "exists: $out"; exit 0; }
$head
$(run $cls val $MQ 0 1 $out ${key}_val${VSFX}_${cls}_tau${TAU}_pg)
EOT
  echo "queued pgvector val job for $key"
else
  MQ=${MQ:-1000}
  sfx=""; [ $MQ -lt 1000 ] && sfx=_q$MQ
  n=0
  mkdir -p result/main/pq
  for c in $CLS; do
    n=$((n + 1))
    out=result/main/${key}_test_${c}_tau${TAU}_pg.csv
    scripts/common/run_job.sh timing "${pre}_$(printf %02d $n)_mainpg_${key}_test_${c}_tau$TAU" > /dev/null <<EOT
[ -s $out ] && { echo "exists: $out"; exit 0; }
$head
$(run $c test $MQ 1 3 $out ${key}_test_${c}_tau${TAU}_pg$sfx "--per-query-out result/main/pq/${key}_test_${c}_tau${TAU}_pg.csv")
EOT
  done
  echo "queued $n pgvector test jobs for $key"
fi
