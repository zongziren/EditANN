#!/usr/bin/env bash
# Section 5.3 (query categories) and the tau effect, on the main index of a representative dataset
# (its T equals the largest candidate tau, so every candidate tau runs on the same index).
#   fq    (build jobs) |F_Q| of every query (generate_groundtruth --fq-count-out; the ground truth it
#         writes to a temporary file must equal the existing one, and is then removed): op queries (ins/del/sub/mix) at every
#         candidate tau, and the test queries (query set CLS) at every candidate tau.
#         Output result/fq_size/<key>_<query set>_tau<t>.csv (query,fq_size).
#   op    (timing jobs) the op queries (1000 each): EditANN final configuration and ED-Pre at every
#         candidate tau, HNSW-PF at the selected tau; warmup 1, repeats 1.
#         Output result/edit_ops/<key>_<set>_tau<t>.csv for the sets OPS of scripts/common/config.sh (+ pq/).
#   tau   (timing jobs) the test queries (1000) at every candidate tau: EditANN final
#         configuration, HNSW-PF and ED-Pre; warmup 1, repeats 1.
#         Output result/tau/<key>_<query set>_tau<t>.csv (+ pq/ per-query file).
# Extra budgets: with XBUD=50000,100000 the op/tau stages run EditANN only, with these budgets, into
# result/edit_ops_large and result/tau_large (used for the SIFT edit-operation sets, on which EditANN does
# not reach recall 0.90 within B = 20000;
# scripts/report/query_variation.py merges them into the summary).
# Usage: [XBUD=50000,100000] scripts/run/query_variation.sh <key> <fq|op|tau>
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
key=$1; stage=$2
cfg "$key"
case $key in
  ssh) TAUS="1 2 3" ;; uniprot) TAUS="2 3 5 8 10" ;; oas) TAUS="2 4 6 8" ;; sift) TAUS="1 2 3" ;;
  *) echo "no candidate tau list for $key" >&2; exit 1 ;;
esac
BUD=1,2,3,5,10,20,50,100,140,200,280,400,500,700,1000,1400,2000,2800,4000,5000,7000,10000,20000
X=""; [ -n "${XBUD:-}" ] && { BUD=$XBUD; X=_large; }
PFB=10,12,15,20,30,40,50,70,100,150,200,300,500,1000,2000,5000,10000,100000
m="--methods editann"; [ "$S" -gt 0 ] && m="--methods editann_ge --entry-k $S"
cs=""; [ "$RHO" -gt 0 ] && cs="--count-seed $RHO"
ea="--use-certs 1 --count-filter 1 --nav-dist hnswlib $m $cs --label editann"
n=0
job() {  # <name> <out> <commands>; one timing job
  n=$((n + 1))
  scripts/common/run_job.sh timing "$1" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
[ -s $2 ] && { echo "exists: $2"; exit 0; }
: > $2.tmp; rm -f $(dirname $2)/pq/$(basename $2).tmp
$3
[ -f $(dirname $2)/pq/$(basename $2).tmp ] && mv $(dirname $2)/pq/$(basename $2).tmp $(dirname $2)/pq/$(basename $2)
mv $2.tmp $2
EOT
}
runs() {  # <query set> <tau> <out> <methods: ea pf ed>
  local c=$1 t=$2 o=$3; shift 3
  local q="--dataset dataset/$D --queries dataset/$D/query_test_$c.txt --source-ids dataset/$D/source_ids_test_$c.txt \
--gt dataset/$D/groundtruth_test_${c}_tau$t.txt --tau $t --k 10 --metric $M --seed 42 --load-index $IDX --warmup 1 --repeats 1"
  local io="--out $o.tmp --manifest $o.build.txt --per-query-out $(dirname $o)/pq/$(basename $o).tmp"
  local tg=${key}_test_${c}_tau${t}_T${T}_ell${ELL}_rho${RHO}_S${S}
  for x in "$@"; do
    case $x in
      ea) echo "\$B/editann_bench $q $ea --budget $BUD --threads 1 --tag ${tg}_ea $io" ;;
      pf) echo "\$B/editann_bench $q --methods hnsw_pf --hnsw-index $H --pf-budget $PFB --threads 16 --tag ${tg}_pf $io" ;;
      ed) echo "\$B/editann_bench $q --methods ed_pre --threads 16 --tag ${tg}_edpre $io" ;;
    esac
  done
}
case $stage in
fq)
  F=result/fq_size; mkdir -p $F
  cmds=""
  for t in $TAUS; do
    for c in $OPS $CLS; do
      o=$F/${key}_${c}_tau$t.csv
      cmds+="[ -s $o ] || { \$B/generate_groundtruth --vectors dataset/$D/vectors.fvecs --strings dataset/$D/strings.txt \
--queries dataset/$D/query_test_$c.txt --source-ids dataset/$D/source_ids_test_$c.txt --tau $t --k 10 --metric $M \
--out $o.gt.tmp --fq-count-out $o.tmp && cmp $o.gt.tmp dataset/$D/groundtruth_test_${c}_tau$t.txt && rm -f $o.gt.tmp && mv $o.tmp $o; }"$'\n'
    done
  done
  scripts/common/run_job.sh build "fq_$key" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
$cmds
echo "fq counts done for $key"
EOT
  echo "ran fq job for $key" ;;
op)
  O=result/edit_ops$X; mkdir -p $O/pq
  for c in $OPS; do
    for t in $TAUS; do
      o=$O/${key}_${c}_tau$t.csv
      if [ -n "$X" ]; then job ops${X}_${key}_${c}_tau$t $o "$(runs $c $t $o ea)"
      elif [ $t = $TAU ]; then job ops_${key}_${c}_tau$t $o "$(runs $c $t $o ea pf ed)"
      else job ops_${key}_${c}_tau$t $o "$(runs $c $t $o ea ed)"; fi
    done
  done
  echo "ran $n 5.3 jobs for $key" ;;
tau)
  O=result/tau$X; mkdir -p $O/pq
  for c in $CLS; do
    for t in $TAUS; do
      o=$O/${key}_${c}_tau$t.csv
      if [ -n "$X" ]; then job tau${X}_${key}_${c}_tau$t $o "$(runs $c $t $o ea)"
      else job tau_${key}_${c}_tau$t $o "$(runs $c $t $o ea pf ed)"; fi
    done
  done
  echo "ran $n tau-effect jobs for $key" ;;
*) echo "unknown stage $stage" >&2; exit 1 ;;
esac
