#!/usr/bin/env bash
# Main comparison (Section 5.2): test-set runs (timing jobs).
# For one dataset key (settings in scripts/common/config.sh: query set, selected tau, final EditANN
# configuration) and one part, one timing job on the test queries:
#   ea    EditANN final configuration (candidate-first order with preloading ratio RHO, 0 = off; additional
#         start vertices S, 0 = portals only; candidate test; --nav-dist hnswlib; certificates; --label editann),
#         the 31 budgets BUD below on every dataset (B = 50000, 100000 added when recall at B = 20000 < 0.95, which
#         no dataset of the paper needs), and Witness-Scan on the same index
#   ead   EditANN once more with --detailed-timing 1 (warmup 0, repeats 1; not used for QPS)
#   pf    HNSW-PF (M=16, efc=200; K_max grid below) and ED-Pre
#   pfx   HNSW-PF with K_max = 200000 and 300000 (used on ssh, sift and gist; merged into the HNSW-PF curve)
#   pfv   HNSW-PF with efSearch = K_r, 2K_r and 4K_r, and with a single round (efSearch = K_max and 2K_max)
#   pfe   HNSW-PF with a lower bound on efSearch: 64, 128, 256, 512, 1024
#   pf1x  HNSW-PF with a single round, K_max = 200000 and 300000 (ssh, sift, gist)
#         the reports merge pf, pfx, pfdn, pfv, pfe and pf1x into one HNSW-PF curve (the fastest setting at
#         each recall)
#   dd    ED-Pre and EditANN with one threshold test per object and, in the same job, with one per distinct
#         string (--distinct-strings 1, rows ..._ds); for the datasets with repeated strings (ssh, bgl, sift,
#         gist); read by scripts/report/distinct.py only
#   mh    MinHash-LSH (b grid below)
#   cgk   CGK-LSH (m grid below, for every truncation length in CGKL)
#   wsc   exact controls without the graph: Witness-Scan with the length and count tests (witness_scan_cf)
#         and with verification in vector order (witness_sort)
#   pfdn  extra HNSW-PF K_max values XB near recall 0.90 and 0.95 (chosen from the pf / pfx results by
#         scripts/run/extra_budgets.py; merged into the curve)
#   eadn / eaddn  optional, not used in the paper: ea / ead at further EditANN budgets XB (merged into the curves)
#   eaw   EditANN on the first MQ test queries (default 300; warmup 0, repeats 1; counters only, not used for
#         QPS), at the budgets of ea (and XB, if eadn was run): the work table compares baselines
#         that ran on these queries with it (scripts/report/work.py)
# 1000 test queries, warmup 1, repeats 3. Queries always run one at a time on one thread; --threads 16 only speeds up
# building the baseline indexes. A part listed in MQS of scripts/common/config.sh runs on the
# first n test queries (one run would exceed three hours); MQ=<n> overrides it. The CSV tag then ends in "_q<n>".
# Usage: [MQ=300] [XB=..] scripts/run/main.sh <key> <part>
# Output: result/main/<key>_test_<cls>_tau<t>_<part>.csv (+ .build.txt, pq/ per-query file)
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
key=$1; part=$2
cfg "$key"
BUD=1,2,3,5,10,20,30,50,70,100,140,200,280,400,500,600,700,840,1000,1190,1410,1680,2000,2400,2800,3400,4000,5000,7000,10000,20000
PFB=10,12,15,20,30,40,50,70,100,150,200,300,500,1000,2000,5000,10000,100000
PFV=10,12,15,20,30,40,50,70,100,150,200,300,500,1000,2000,5000,10000,20000
PFE=10,50,100,150,200,300,500,1000,2000,5000,10000,20000
case $key in ssh|bgl|sift|gist) PFV=$PFV,50000,100000; PFE=$PFE,50000,100000 ;; esac
DDB=100,200,500,841,1000,1189,1414,1682,2000,2515,3162,3976,5000,10000,20000
MHB=1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,512
CGKM=4,6,8,10,12,16,20,24,32,48,64,96,128,192,256,384,512
[ "$part" = eaw ] && MQ=${MQ:-300}
MQ=${MQ:-$(mq $part)}
O=result/main
mkdir -p $O/pq
n=0
for cls in $CLS; do
  qtag=""; [ "$MQ" != 1000 ] && qtag="_q$MQ"
  name=${key}_test_${cls}_tau${TAU}_$part
  out=$O/$name.csv; pq=$O/pq/$name.csv
  tag=${key}_test_${cls}_tau${TAU}_T${T}_ell${ELL}_rho${RHO}_S${S}$qtag
  common="--dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt \
--gt dataset/$D/groundtruth_test_${cls}_tau$TAU.txt --tau $TAU --k 10 --metric $M --max-queries $MQ --seed 42 --load-index $IDX"
  m="--methods editann"; [ "$S" -gt 0 ] && m="--methods editann_ge --entry-k $S"
  cs=""; [ "$RHO" -gt 0 ] && cs="--count-seed $RHO"
  ea="--use-certs 1 --count-filter 1 --nav-dist hnswlib $m $cs --label editann"
  case $part in
  ea)  cmds="\$B/editann_bench $common $ea --budget \$BUD --warmup 1 --repeats 3 --threads 1 --tag ${tag}_ea --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp
low=\$(python3 -c \"
import csv
r=[float(x['recall']) for x in csv.DictReader(open('$out.tmp')) if x['budget']=='20000']
print(1 if r and max(r) < 0.95 else 0)\")
if [ \"\$low\" = 1 ]; then \$B/editann_bench $common $ea --budget 50000,100000 --warmup 1 --repeats 3 --threads 1 --tag ${tag}_ea --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp; fi
\$B/editann_bench $common --methods witness_scan --warmup 1 --repeats 3 --threads 1 --tag ${tag}_ws --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  eaw) cmds="\$B/editann_bench $common $ea --budget \$BUD${XB:+,$XB} --warmup 0 --repeats 1 --threads 1 --tag ${tag}_eaw --out $out.tmp --manifest $out.build.txt" ;;
  ead) cmds="\$B/editann_bench $common $ea --budget \$BUD --warmup 0 --repeats 1 --threads 1 --detailed-timing 1 --tag ${tag}_ead --out $out.tmp --manifest $out.build.txt" ;;
  pf)  cmds="\$B/editann_bench $common --methods hnsw_pf,ed_pre --hnsw-index $H --pf-budget $PFB --warmup 1 --repeats 3 --threads 16 --tag ${tag}_pf --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  pfx) cmds="\$B/editann_bench $common --methods hnsw_pf --hnsw-index $H --pf-budget 200000,300000 --warmup 1 --repeats 3 --threads 16 --tag ${tag}_pfx --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  pfv) cmds="\$B/editann_bench $common --methods hnsw_pf --pf-ef-mult 1,2,4 --hnsw-index $H --pf-budget $PFV --warmup 1 --repeats 3 --threads 16 --tag ${tag}_pfv --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp
\$B/editann_bench $common --methods hnsw_pf_1r --pf-ef-mult 1,2 --hnsw-index $H --pf-budget $PFV --warmup 1 --repeats 3 --threads 16 --tag ${tag}_pfv1r --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  pfe) cmds="\$B/editann_bench $common --methods hnsw_pf --pf-ef-min 64,128,256,512,1024 --hnsw-index $H --pf-budget $PFE --warmup 1 --repeats 3 --threads 1 --tag ${tag}_pfe --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  pf1x) cmds="\$B/editann_bench $common --methods hnsw_pf_1r --hnsw-index $H --pf-budget 200000,300000 --warmup 1 --repeats 3 --threads 1 --tag ${tag}_pf1x --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  dd)  cmds=""
       for ds in 0 1; do cmds+="\$B/editann_bench $common --methods ed_pre --distinct-strings $ds --warmup 1 --repeats 3 --threads 1 --tag ${tag}_dd --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp
\$B/editann_bench $common $ea --distinct-strings $ds --budget $DDB --warmup 1 --repeats 3 --threads 1 --tag ${tag}_dd --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp"$'\n'; done ;;
  mh)  cmds="\$B/editann_bench $common --methods minhash_lsh --mh-b $MHB --warmup 1 --repeats 3 --threads 16 --tag ${tag}_mh --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  cgk) cmds=""
       for L in $CGKL; do cmds+="\$B/editann_bench $common --methods cgk_lsh --cgk-m $CGKM --cgk-L $L --warmup 1 --repeats 3 --threads 16 --tag ${tag}_cgkL$L --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp"$'\n'; done ;;
  wsc) cmds="\$B/editann_bench $common --methods witness_scan_cf,witness_sort --warmup 1 --repeats 3 --threads 1 --tag ${tag}_wsc --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  eadn) [ -n "${XB:-}" ] || { echo "part eadn needs XB (extra EditANN budgets)" >&2; exit 1; }
       cmds="\$B/editann_bench $common $ea --budget $XB --warmup 1 --repeats 3 --threads 1 --tag ${tag}_eadn --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  eaddn) [ -n "${XB:-}" ] || { echo "part eaddn needs XB (the EditANN budgets of part eadn)" >&2; exit 1; }
       cmds="\$B/editann_bench $common $ea --budget $XB --warmup 0 --repeats 1 --threads 1 --detailed-timing 1 --tag ${tag}_eaddn --out $out.tmp --manifest $out.build.txt" ;;
  pfdn) [ -n "${XB:-}" ] || { echo "part pfdn needs XB (extra HNSW-PF candidate counts)" >&2; exit 1; }
       cmds="\$B/editann_bench $common --methods hnsw_pf --hnsw-index $H --pf-budget $XB --warmup 1 --repeats 3 --threads 16 --tag ${tag}_pfdn --out $out.tmp --manifest $out.build.txt --per-query-out $pq.tmp" ;;
  *) echo "unknown part $part" >&2; exit 1 ;;
  esac
  n=$((n + 1))
  scripts/common/run_job.sh timing "main${part}_$name" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
BUD=$BUD
[ -s $out ] && { echo "exists: $out"; exit 0; }
: > $out.tmp; rm -f $pq.tmp
$cmds
[ -f $pq.tmp ] && mv $pq.tmp $pq
mv $out.tmp $out
EOT
done
echo "ran $n main-comparison $part jobs for $key"
