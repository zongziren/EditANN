#!/usr/bin/env bash
# Main comparison (Section 5.2): test-set runs for the main figure and the speed-up table (serial timing queue, node 0).
# For one dataset key (settings in scripts/common/config.sh: selected tau, both query classes, final EditANN
# configuration) and one part, queue one job per query class:
#   ea    EditANN final configuration (count seeding R, 0 = off; global entry S, 0 = portal start; count
#         filter; --nav-dist hnswlib; certificates; --label editann), budgets as below (B = 50000, 100000
#         added when recall at B = 20000 < 0.95), and Witness-Scan on the same index
#   ead   EditANN once more with --detailed-timing 1 (warmup 0, repeats 1; not used for QPS)
#   pf    HNSW-PF (M=16, efc=200; K_max grid below) and ED-Pre
#   pfx   HNSW-PF with K_max = 200000 and 300000 (used on ssh, sift and gist; merged into the HNSW-PF curve)
#   mh    MinHash-LSH (b grid below)
#   cgk   CGK-LSH (m grid below, for every truncation length in CGKL)
# 1000 test queries per class, warmup 1, repeats 3; MQ=<n> limits a part to the first n test queries
# (only when one run of that method on that cell would exceed 3 hours; the CSV tag gets "_q<n>").
# Usage: [MQ=300] [CLASSES="noise heldout"] scripts/run/main.sh <commit> <order prefix> <key> <part>
# Output: result/main/<key>_test_<cls>_tau<t>_<part>.csv (+ .build.txt, pq/ per-query file)
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
commit=$1; pre=$2; key=$3; part=$4
cfg "$key"
BUD=1,2,3,5,10,20,50,100,200,500,1000,2000,5000,10000,20000
PFB=10,12,15,20,30,40,50,70,100,150,200,300,500,1000,2000,5000,10000,100000
MHB=1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,512
CGKM=4,6,8,10,12,16,20,24,32,48,64,96,128,192,256,384,512
MQ=${MQ:-1000}
O=result/main
mkdir -p $O/pq
n=0
for cls in ${CLASSES:-$CLS}; do
  qtag=""; [ "$MQ" != 1000 ] && qtag="_q$MQ"
  name=${key}_test_${cls}_tau${TAU}_$part
  out=$O/$name.csv; pq=$O/pq/$name.csv
  tag=${key}_test_${cls}_tau${TAU}_T${T}_ell${ELL}_R${R}_S${S}$qtag
  common="--dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt \
--gt dataset/$D/groundtruth_test_${cls}_tau$TAU.txt --tau $TAU --k 10 --metric $M --max-queries $MQ --seed 42 --load-index $IDX"
  m="--methods editann"; [ "$S" -gt 0 ] && m="--methods editann_ge --entry-k $S"
  cs=""; [ "$R" -gt 0 ] && cs="--count-seed $R"
  ea="--use-certs 1 --count-filter 1 --nav-dist hnswlib $m $cs --label editann"
  case $part in
  ea)  cmds="\$B/editann_bench $common $ea --budget \$BUD --warmup 1 --repeats 3 --threads 1 --tag ${tag}_ea --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp
low=\$(python3 -c \"
import csv
r=[float(x['recall']) for x in csv.DictReader(open('$out.tmp')) if x['budget']=='20000']
print(1 if r and max(r) < 0.95 else 0)\")
if [ \"\$low\" = 1 ]; then \$B/editann_bench $common $ea --budget 50000,100000 --warmup 1 --repeats 3 --threads 1 --tag ${tag}_ea --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp; fi
\$B/editann_bench $common --methods witness_scan --warmup 1 --repeats 3 --threads 1 --tag ${tag}_ws --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  ead) cmds="\$B/editann_bench $common $ea --budget \$BUD --warmup 0 --repeats 1 --threads 1 --detailed-timing 1 --tag ${tag}_ead --out $out.tmp --manifest $out.build.txt" ;;
  pf)  cmds="\$B/editann_bench $common --methods hnsw_pf,ed_pre --hnsw-index $H --pf-budget $PFB --warmup 1 --repeats 3 --threads 16 --tag ${tag}_pf --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  pfx) cmds="\$B/editann_bench $common --methods hnsw_pf --hnsw-index $H --pf-budget 200000,300000 --warmup 1 --repeats 3 --threads 16 --tag ${tag}_pfx --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  mh)  cmds="\$B/editann_bench $common --methods minhash_lsh --mh-b $MHB --warmup 1 --repeats 3 --threads 16 --tag ${tag}_mh --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  cgk) cmds=""
       for L in $CGKL; do cmds+="\$B/editann_bench $common --methods cgk_lsh --cgk-m $CGKM --cgk-L $L --warmup 1 --repeats 3 --threads 16 --tag ${tag}_cgkL$L --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp"$'\n'; done ;;
  *) echo "unknown part $part" >&2; exit 1 ;;
  esac
  n=$((n + 1))
  scripts/common/run_job.sh timing "${pre}_$(printf %02d $n)_main${part}_$name" > /dev/null <<EOT
B=\$(scripts/common/build_at_commit.sh $commit)
BUD=$BUD
[ -s $out ] && { echo "exists: $out"; exit 0; }
: > $out.tmp; rm -f $pq.tmp
$cmds
[ -f $pq.tmp ] && mv $pq.tmp $pq
mv $out.tmp $out
EOT
done
echo "queued $n main-comparison $part jobs for $key (prefix ${pre}_)"
