#!/usr/bin/env bash
# Section 5.3 (query categories) and the tau effect, on the main index of a representative dataset
# (its T equals the largest candidate tau, so every candidate tau runs on the same index).
#   fq    (build queue, node 1) |F_Q| of every query (generate_groundtruth --fq-count-out; the ground truth it
#         writes to a temporary file must equal the existing one, and is then removed): op queries (ins/del/sub/mix) at every
#         candidate tau, and both test classes at every candidate tau.
#         Output result/phase6/s3/fq/<key>_<class>_tau<t>.csv (query,fq_size).
#   op    (timing queue, node 0) the op queries (1000 each): EditANN final configuration and ED-Pre at every
#         candidate tau, HNSW-PF at the selected tau; warmup 1, repeats 1.
#         Output result/phase6/s3/s53/<key>_op<type>_tau<t>.csv (+ pq/ per-query file).
#   tau   (timing queue, node 0) both test classes (1000 queries) at every candidate tau: EditANN final
#         configuration, HNSW-PF and ED-Pre; warmup 1, repeats 1.
#         Output result/phase6/s3/tau/<key>_<class>_tau<t>.csv (+ pq/ per-query file).
# Extra budgets: with XBUD=50000,100000 the op/tau stages queue EditANN only, with these budgets, into
# result/phase6/s3/s53x and result/phase6/s3/taux (used for SIFT, whose main grid reaches B = 100000;
# scripts/phase6_s53_report.py merges them into the summary).
# Usage: [XBUD=50000,100000] scripts/phase6_s53_jobs.sh <commit> <order prefix> <key> <fq|op|tau>
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/phase6_cfg.sh
commit=$1; pre=$2; key=$3; stage=$4
cfg "$key"
case $key in
  ssh) TAUS="1 2 3" ;; uniprot) TAUS="2 3 5 8 10" ;; oas) TAUS="2 4 6 8" ;; sift) TAUS="1 2 3" ;;
  *) echo "no candidate tau list for $key" >&2; exit 1 ;;
esac
BUD=1,2,3,5,10,20,50,100,200,500,1000,2000,5000,10000,20000
X=""; [ -n "${XBUD:-}" ] && { BUD=$XBUD; X=x; }
PFB=10,12,15,20,30,40,50,70,100,150,200,300,500,1000,2000,5000,10000,100000
m="--methods editann"; [ "$S" -gt 0 ] && m="--methods editann_ge --entry-k $S"
cs=""; [ "$R" -gt 0 ] && cs="--count-seed $R"
ea="--use-certs 1 --count-filter 1 --nav-dist hnswlib $m $cs --label editann"
n=0
job() {  # <name> <out> <commands>; queued on the timing queue
  n=$((n + 1))
  scripts/run_job.sh timing "${pre}_$(printf %02d $n)_$1" > /dev/null <<EOT
B=\$(scripts/build_at_commit.sh $commit)
[ -s $2 ] && { echo "exists: $2"; exit 0; }
: > $2.tmp; rm -f $(dirname $2)/pq/$(basename $2).tmp
$3
[ -f $(dirname $2)/pq/$(basename $2).tmp ] && mv $(dirname $2)/pq/$(basename $2).tmp $(dirname $2)/pq/$(basename $2)
mv $2.tmp $2
EOT
}
runs() {  # <query class> <tau> <out> <methods: ea pf ed>
  local c=$1 t=$2 o=$3; shift 3
  local q="--dataset dataset/$D --queries dataset/$D/query_test_$c.txt --source-ids dataset/$D/source_ids_test_$c.txt \
--gt dataset/$D/groundtruth_test_${c}_tau$t.txt --tau $t --k 10 --metric $M --seed 42 --load-index $IDX --warmup 1 --repeats 1"
  local io="--out $o.tmp --manifest $o.build.txt --per-query-out $(dirname $o)/pq/$(basename $o).tmp"
  local tg=${key}_test_${c}_tau${t}_T${T}_ell${ELL}_R${R}_S${S}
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
  F=result/phase6/s3/fq; mkdir -p $F
  cmds=""
  for t in $TAUS; do
    for c in opins opdel opsub opmix $CLS; do
      o=$F/${key}_${c}_tau$t.csv
      cmds+="[ -s $o ] || { \$B/generate_groundtruth --vectors dataset/$D/vectors.fvecs --strings dataset/$D/strings.txt \
--queries dataset/$D/query_test_$c.txt --source-ids dataset/$D/source_ids_test_$c.txt --tau $t --k 10 --metric $M \
--out $o.gt.tmp --fq-count-out $o.tmp && cmp $o.gt.tmp dataset/$D/groundtruth_test_${c}_tau$t.txt && rm -f $o.gt.tmp && mv $o.tmp $o; }"$'\n'
    done
  done
  scripts/run_job.sh build "${pre}_s53_fq_$key" > /dev/null <<EOT
B=\$(scripts/build_at_commit.sh $commit)
$cmds
echo "fq counts done for $key"
EOT
  echo "queued fq job for $key" ;;
op)
  O=result/phase6/s3/s53$X; mkdir -p $O/pq
  for c in opins opdel opsub opmix; do
    for t in $TAUS; do
      o=$O/${key}_${c}_tau$t.csv
      if [ -n "$X" ]; then job s53${X}_${key}_${c}_tau$t $o "$(runs $c $t $o ea)"
      elif [ $t = $TAU ]; then job s53_${key}_${c}_tau$t $o "$(runs $c $t $o ea pf ed)"
      else job s53_${key}_${c}_tau$t $o "$(runs $c $t $o ea ed)"; fi
    done
  done
  echo "queued $n 5.3 jobs for $key" ;;
tau)
  O=result/phase6/s3/tau$X; mkdir -p $O/pq
  for c in $CLS; do
    for t in $TAUS; do
      o=$O/${key}_${c}_tau$t.csv
      if [ -n "$X" ]; then job tau${X}_${key}_${c}_tau$t $o "$(runs $c $t $o ea)"
      else job tau_${key}_${c}_tau$t $o "$(runs $c $t $o ea pf ed)"; fi
    done
  done
  echo "queued $n tau-effect jobs for $key" ;;
*) echo "unknown stage $stage" >&2; exit 1 ;;
esac
