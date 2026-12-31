#!/usr/bin/env bash
# Effect of k (Section 5.3): k in {50, 100} on the main-comparison cell of a dataset (selected tau;
# k = 10 is the main-comparison run).
#   gt    (build jobs) ground truth for k = 50 and 100 (generate_groundtruth, oracle check on 5 queries)
#         dataset/<D>/groundtruth_test_<cls>_tau<t>_k<k>.txt
#   time  (timing jobs) first 1000 test queries, warmup 1, repeats 1: EditANN final configuration
#         (the budgets >= k/10 of the grid below), HNSW-PF (K grid values >= k) and ED-Pre.
#         Output result/k/<key>_k<k>.csv (+ pq/ per-query file)
#   HNSW-PF settings of the main comparison (timing jobs, same queries; K_max values >= k):
#   pfv   efSearch = K_r, 2K_r and 4K_r, and a single round with efSearch = K_max and 2K_max
#   pfe   lower bounds on efSearch: 64, 128, 256, 512, 1024 (64 is skipped at k = 100, where every K_r >= 100)
#   pfx   (ssh, sift, gist) K_max = 200000 and 300000, in rounds and in a single round
#   dn    (optional, not used in the paper) extra EditANN budgets and HNSW-PF K_max values near recall 0.90 and 0.95, chosen from the results of
#         stage time by scripts/run/extra_budgets.py
#         Output result/k/<key>_k<k>_<stage>.csv; scripts/report/k.py merges the HNSW-PF rows into one curve
# Usage: scripts/run/k.sh <key> <gt|time|pfv|pfe|pfx|dn>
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
  case $stage in time|pfv|pfe|dn) ;;
  pfx) case $key in ssh|sift|gist) ;; *) echo "stage pfx is for ssh, sift and gist" >&2; exit 1 ;; esac ;;
  *) echo "unknown stage $stage" >&2; exit 1 ;; esac
  ge() { echo "$1" | tr , '\n' | LC_ALL=C awk -v k=$2 '$1>=k' | paste -sd,; }
  PFV=50,70,100,150,200,300,500,1000,2000,5000,10000,20000
  PFE=50,100,150,200,300,500,1000,2000,5000,10000,20000
  case $key in ssh|bgl|sift|gist) PFV=$PFV,50000,100000; PFE=$PFE,50000,100000 ;; esac
  n=0
  for k in 50 100; do
    BUD=$(echo 1,2,3,5,10,20,50,100,140,200,280,400,500,700,1000,1400,2000,2800,4000,5000,7000,10000,20000,50000 | tr , '\n' | LC_ALL=C awk -v k=$k '$1*10>=k' | paste -sd,)
    PFB=$(ge 50,70,100,150,200,300,500,1000,2000,5000,10000,100000 $k)
    name=${key}_k$k; [ $stage = time ] || name+=_$stage
    o=$O/$name.csv; p=$O/pq/$name.csv
    q="--dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt \
--gt dataset/$D/groundtruth_test_${cls}_tau${TAU}_k$k.txt --tau $TAU --k $k --metric $M --seed 42 --load-index $IDX --warmup 1 --repeats 1"
    io="--out $o.tmp --manifest $o.build.txt --per-query-out $p.tmp"
    tg=${key}_test_${cls}_tau${TAU}_k${k}_T${T}_ell${ELL}_rho${RHO}_S${S}
    ea="\$B/editann_bench $q --use-certs 1 --count-filter 1 --nav-dist hnswlib $m $cs --label editann --threads 1"
    pf="\$B/editann_bench $q --hnsw-index $H --threads 1"
    case $stage in
    time) cmds="$ea --budget $BUD --tag ${tg}_ea $io
\$B/editann_bench $q --methods hnsw_pf --hnsw-index $H --pf-budget $PFB --threads 16 --tag ${tg}_pf $io
\$B/editann_bench $q --methods ed_pre --threads 16 --tag ${tg}_edpre $io" ;;
    pfv)  cmds="$pf --methods hnsw_pf --pf-ef-mult 1,2,4 --pf-budget $(ge $PFV $k) --tag ${tg}_pfv $io
$pf --methods hnsw_pf_1r --pf-ef-mult 1,2 --pf-budget $(ge $PFV $k) --tag ${tg}_pfv1r $io" ;;
    pfe)  f=64,128,256,512,1024; [ $k = 100 ] && f=128,256,512,1024
          cmds="$pf --methods hnsw_pf --pf-ef-min $f --pf-budget $(ge $PFE $k) --tag ${tg}_pfe $io" ;;
    pfx)  cmds="$pf --methods hnsw_pf --pf-budget 200000,300000 --tag ${tg}_pfx $io
$pf --methods hnsw_pf_1r --pf-budget 200000,300000 --tag ${tg}_pf1x $io" ;;
    dn)   XE=$(python3 scripts/run/extra_budgets.py $key ea $k); XP=$(python3 scripts/run/extra_budgets.py $key pf $k)
          cmds="${XE:+$ea --budget $XE --tag ${tg}_eadn $io}
${XP:+$pf --methods hnsw_pf --pf-budget $XP --tag ${tg}_pfdn $io}"
          [ -n "$XE$XP" ] || { echo "k = $k: no extra value"; continue; } ;;
    esac
    n=$((n + 1))
    scripts/common/run_job.sh timing "k_$name" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
if [ -s $o ]; then grep -q "_test_${cls}_tau" $o && { echo "exists: $o"; exit 0; }
  echo "$o holds results of another query set (expected $cls): move it away" >&2; exit 1; fi
: > $o.tmp; rm -f $p.tmp
$cmds
mv $p.tmp $p
mv $o.tmp $o
EOT
  done
  echo "ran $n k jobs ($stage) for $key"
fi
