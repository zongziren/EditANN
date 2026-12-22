#!/usr/bin/env bash
# Effect of k (Section 5.3): k in {50, 100} on the main-comparison cell of a dataset (selected tau;
# k = 10 is the main-comparison run).
#   gt    (build jobs) ground truth for k = 50 and 100 (generate_groundtruth, oracle check on 5 queries)
#         dataset/<D>/groundtruth_test_<cls>_tau<t>_k<k>.txt
#   time  (timing jobs) first 1000 test queries, warmup 1, repeats 1: EditANN final configuration
#         (budgets >= k/10 of the k = 10 grid), HNSW-PF (K grid values >= k) and ED-Pre.
#         Output result/k/<key>_k<k>.csv (+ pq/ per-query file)
# Usage: scripts/run/k.sh <key> <gt|time>
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
key=$1; stage=$2
cfg "$key"
cls=$CLS
O=result/k
mkdir -p $O/pq
m="--methods editann"; [ "$S" -gt 0 ] && m="--methods editann_ge --entry-k $S"
cs=""; [ "$RHO" -gt 0 ] && cs="--count-seed $RHO"
if [ $stage = gt ]; then
  cmds=""
  for k in 50 100; do
    g=dataset/$D/groundtruth_test_${cls}_tau${TAU}_k$k.txt
    cmds+="[ -s $g ] || \$B/generate_groundtruth --vectors dataset/$D/vectors.fvecs --strings dataset/$D/strings.txt \
--queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt --tau $TAU --k $k --metric $M \
--check-oracle 5 --out $g"$'\n'
  done
  scripts/common/run_job.sh build "kgt_$key" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
$cmds
EOT
  echo "ran k gt job for $key"
else
  n=0
  for k in 50 100; do
    BUD=$(echo 1,2,3,5,10,20,50,100,200,500,1000,2000,5000,10000,20000,50000 | tr , '\n' | LC_ALL=C awk -v k=$k '$1*10>=k' | paste -sd,)
    PFB=$(echo 10,12,15,20,30,40,50,70,100,150,200,300,500,1000,2000,5000,10000,100000 | tr , '\n' | LC_ALL=C awk -v k=$k '$1>=k' | paste -sd,)
    o=$O/${key}_k$k.csv; p=$O/pq/${key}_k$k.csv
    q="--dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt \
--gt dataset/$D/groundtruth_test_${cls}_tau${TAU}_k$k.txt --tau $TAU --k $k --metric $M --seed 42 --load-index $IDX --warmup 1 --repeats 1"
    io="--out $o.tmp --manifest $o.build.txt --per-query-out $p.tmp"
    tg=${key}_test_${cls}_tau${TAU}_k${k}_T${T}_ell${ELL}_rho${RHO}_S${S}
    n=$((n + 1))
    scripts/common/run_job.sh timing "k_${key}_k$k" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
if [ -s $o ]; then grep -q "_test_${cls}_tau" $o && { echo "exists: $o"; exit 0; }
  echo "$o holds results of another query set (expected $cls): move it away" >&2; exit 1; fi
: > $o.tmp; rm -f $p.tmp
\$B/editann_bench $q --use-certs 1 --count-filter 1 --nav-dist hnswlib $m $cs --label editann --budget $BUD --threads 1 --tag ${tg}_ea $io
\$B/editann_bench $q --methods hnsw_pf --hnsw-index $H --pf-budget $PFB --threads 16 --tag ${tg}_pf $io
\$B/editann_bench $q --methods ed_pre --threads 16 --tag ${tg}_edpre $io
mv $p.tmp $p
mv $o.tmp $o
EOT
  done
  echo "ran $n k jobs for $key"
fi
