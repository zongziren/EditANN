#!/usr/bin/env bash
# Section 5.6 (ablations) and the build-parameter part of the parameter sweep.
#   build  (build jobs, 32 threads): one index per variant of the final (T, ell) index, saved to
#          result/index/ablation/ (+ global-entry sidecar when S > 0):
#            g0 / b0 / f0 / c0   objective term removed (lambda_g / lambda_b / lambda_f (load) / lambda_c = 0)
#            fixed               fixed-position witnesses (init fixed, no optimization)
#            random              random disjoint witnesses (init random, no optimization)
#            freq                lowest-frequency witnesses (init freq, no optimization): the initialization of Algorithm 1
#            skel                backbone only (navigation degree R = 0)
#            R5 / R10 / R40      navigation degree 5 / 10 / 40 (memory-matched comparisons, R sweep)
#          VARIANTS overrides the list.
#   time   (timing jobs): the final query configuration on the first 1000 test queries (warmup 1, repeats 1;
#          budgets BUD, plus XBUD; the paper uses XBUD=50000,100000 on bgl) on every variant index, plus on the main index:
#            main                the final configuration (reference)
#            nocert              certificates not used (--use-certs 0)
#            gfb                 graph-free control with a budget (witness_sort_budget): the candidates of
#                                Witness-Sort in the navigation-distance order, the best B verified
#          and one search option toggled relative to the final configuration (Table 4, last two rows):
#            the variant without candidate-first order (and preloading) / without additional start vertices
#            when the final configuration uses the option, otherwise the variant that adds it
#            (preloading ratio 64, S = 64). Named by the options they use: plain (neither), cf
#            (candidate-first order with preloading), start (additional start vertices), cf_start (both).
#   layout (timing jobs; Section 5.5): shared physical edges vs per-group edges (editann_bench --edge-layout) on the main index, the same binary for both, final query configuration;
#          output <key>_layout_shared.csv / <key>_layout_pergroup.csv (the per-group size is in the manifest)
# Usage: [VARIANTS="g0 b0 ..."] [XBUD=50000,100000] scripts/run/ablation.sh <key> <build|time|layout>
# Output: result/ablation/<key>_<variant>.csv (+ .build.txt, pq/ per-query file)
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
key=$1; stage=$2
cfg "$key"
cls=$CLS
O=result/ablation; I=result/index/ablation
mkdir -p $O/pq $I
BUD=1,2,3,5,10,20,50,100,140,200,280,400,500,700,1000,1400,2000,2800,4000,5000,7000,10000,20000${XBUD:+,$XBUD}
VARIANTS=${VARIANTS:-"g0 b0 f0 c0 fixed random freq skel R5 R10 R40"}
opt() {
  case $1 in
  g0) echo "--lambda-g 0 --R 20" ;; b0) echo "--lambda-b 0 --R 20" ;; f0) echo "--lambda-f 0 --R 20" ;;
  c0) echo "--lambda-c 0 --R 20" ;; fixed) echo "--init fixed --optimize 0 --R 20" ;;
  random) echo "--init random --optimize 0 --R 20" ;; freq) echo "--init freq --optimize 0 --R 20" ;; skel) echo "--R 0" ;;
  R5) echo "--R 5" ;; R10) echo "--R 10" ;; R40) echo "--R 40" ;;
  *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}
q="--dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt \
--gt dataset/$D/groundtruth_test_${cls}_tau$TAU.txt --tau $TAU --k 10 --metric $M --seed 42"
mfin="--methods editann"; [ "$S" -gt 0 ] && mfin="--methods editann_ge --entry-k $S"
cs=""; [ "$RHO" -gt 0 ] && cs="--count-seed $RHO"
n=0
if [ $stage = build ]; then
  for v in $VARIANTS; do
    vi=$I/${D}_T${T}_ell${ELL}_$v.idx
    ge=""; [ "$S" -gt 0 ] && ge="--ge-index $vi.ge.hnsw --ge-build-only 1"
    n=$((n + 1))
    scripts/common/run_job.sh build "ablbuild_${key}_$v" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
[ -s $vi ] && [ -z "$ge" -o -s $vi.ge.hnsw.meta ] && { echo "exists: $vi"; exit 0; }
\$B/editann_bench --dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --metric $M --T $T --ell $ELL $(opt $v) \
  --certs 1 --knn 16 --knn-method hnsw --seed 42 --threads 32 --save-index $vi $ge --max-queries 1 --methods editann \
  --budget 1 --warmup 0 --repeats 1 --tag ${key}_abl_${v}_build --manifest $O/${key}_${v}_build.txt --out $O/${key}_${v}_build.csv
EOT
  done
elif [ $stage = layout ]; then
  for lay in shared pergroup; do
    out=$O/${key}_layout_$lay.csv
    n=$((n + 1))
    scripts/common/run_job.sh timing "abl_${key}_layout_$lay" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
if [ -s $out ]; then grep -q "_test_${cls}_tau" $out && { echo "exists: $out"; exit 0; }
  echo "$out holds results of another query set (expected $cls): move it away" >&2; exit 1; fi
\$B/editann_bench $q --load-index $IDX --use-certs 1 --count-filter 1 --nav-dist hnswlib $mfin $cs \\
  --edge-layout $lay --label editann --budget $BUD --warmup 1 --repeats 1 --threads 1 --tag ${key}_test_${cls}_tau${TAU}_abl_layout_$lay \\
  --out $out.tmp --manifest $out.build.txt --per-query-out $O/pq/${key}_layout_$lay.csv.tmp
mv $O/pq/${key}_layout_$lay.csv.tmp $O/pq/${key}_layout_$lay.csv
mv $out.tmp $out
EOT
  done
else
  jobs=()
  for v in $VARIANTS; do
    vi=$I/${D}_T${T}_ell${ELL}_$v.idx
    ge=""; [ "$S" -gt 0 ] && ge="--ge-index $vi.ge.hnsw"
    jobs+=("$v|\$B/editann_bench $q --load-index $vi $ge --use-certs 1 --count-filter 1 --nav-dist hnswlib $mfin $cs --label editann --budget \$BUD")
  done
  jobs+=("main|\$B/editann_bench $q --load-index $IDX --use-certs 1 --count-filter 1 --nav-dist hnswlib $mfin $cs --label editann --budget \$BUD")
  jobs+=("nocert|\$B/editann_bench $q --load-index $IDX --use-certs 0 --count-filter 1 --nav-dist hnswlib $mfin $cs --label editann --budget \$BUD")
  jobs+=("gfb|\$B/editann_bench $q --load-index $IDX --nav-dist hnswlib --methods witness_sort_budget --budget \$BUD")
  cf=0; [ "$RHO" -gt 0 ] && cf=1
  st=0; [ "$S" -gt 0 ] && st=1
  rho=$RHO; [ "$rho" -eq 0 ] && rho=64
  sk=$S; [ "$sk" -eq 0 ] && sk=64
  for state in "$((1 - cf)) $st" "$cf $((1 - st))"; do
    read -r c e <<< "$state"
    name=plain; [ $c = 1 ] && name=cf; [ $e = 1 ] && name=start; [ $c = 1 ] && [ $e = 1 ] && name=cf_start
    m="--methods editann"; [ $e = 1 ] && m="--methods editann_ge --entry-k $sk"
    o=""; [ $c = 1 ] && o="--count-seed $rho"
    jobs+=("$name|\$B/editann_bench $q --load-index $IDX --use-certs 1 --count-filter 1 --nav-dist hnswlib $m $o --label editann --budget \$BUD")
  done
  for j in "${jobs[@]}"; do
    v=${j%%|*}; cmd=${j#*|}
    out=$O/${key}_$v.csv
    n=$((n + 1))
    scripts/common/run_job.sh timing "abl_${key}_$v" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
BUD=$BUD
if [ -s $out ]; then grep -q "_test_${cls}_tau" $out && { echo "exists: $out"; exit 0; }
  echo "$out holds results of another query set (expected $cls): move it away" >&2; exit 1; fi
$cmd --warmup 1 --repeats 1 --threads 1 --tag ${key}_test_${cls}_tau${TAU}_abl_$v --out $out.tmp --manifest $out.build.txt --per-query-out $O/pq/${key}_$v.csv.tmp
mv $O/pq/${key}_$v.csv.tmp $O/pq/${key}_$v.csv
mv $out.tmp $out
EOT
  done
fi
echo "ran $n 5.6 $stage jobs for $key"
