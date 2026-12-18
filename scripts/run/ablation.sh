#!/usr/bin/env bash
# Section 5.6 (ablations) and the build-parameter part of the parameter sweep.
#   build  (build queue, node 1, 32 threads): one index per variant of the final (T, ell) index, saved to
#          result/index/ablation/ (+ global-entry sidecar when S > 0):
#            g0 / b0 / f0 / c0   objective term removed (lambda_g / lambda_b / lambda_f (load) / lambda_c = 0)
#            fixed               fixed-position witnesses (init fixed, no optimization)
#            random              random disjoint witnesses (init random, no optimization)
#            skel                backbone only (navigation degree R = 0)
#            R5 / R10 / R40      navigation degree 5 / 10 / 40 (memory-matched comparisons, R sweep)
#          VARIANTS overrides the list; EXTRA_<variant> is not supported (the variant names fix the options).
#   time   (timing queue, node 0): the final query configuration on the first 1000 test queries of the selected
#          class (warmup 1, repeats 1; budgets as in scripts/run/main.sh) on every variant index, plus on the main index:
#            main                the final configuration (reference)
#            nocert              certificates not used (--use-certs 0)
#            orig / seed / entry / seed_entry   count seeding and global entry ablation (R = final R or 64
#                                when the final R is 0; S = 64)
#   layout (timing queue, node 0): shared physical edges vs per-group edges (editann_bench --edge-layout,
#          commit c9cfdc9 or later) on the main index, the same binary for both, final query configuration;
#          output <key>_layout_shared.csv / <key>_layout_pergroup.csv (the per-group size is in the manifest)
# Usage: [VARIANTS="g0 b0 ..."] scripts/run/ablation.sh <commit> <order prefix> <key> <build|time|layout>
# Output: result/ablation/<key>_<variant>.csv (+ .build.txt)
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
commit=$1; pre=$2; key=$3; stage=$4
cfg "$key"
cls=${CLS%% *}
O=result/ablation; I=result/index/ablation
mkdir -p $O $I
BUD=1,2,3,5,10,20,50,100,200,500,1000,2000,5000,10000,20000
VARIANTS=${VARIANTS:-"g0 b0 f0 c0 fixed random skel R5 R10 R40"}
opt() {
  case $1 in
  g0) echo "--lambda-g 0 --R 20" ;; b0) echo "--lambda-b 0 --R 20" ;; f0) echo "--lambda-f 0 --R 20" ;;
  c0) echo "--lambda-c 0 --R 20" ;; fixed) echo "--init fixed --optimize 0 --R 20" ;;
  random) echo "--init random --optimize 0 --R 20" ;; skel) echo "--R 0" ;;
  R5) echo "--R 5" ;; R10) echo "--R 10" ;; R40) echo "--R 40" ;;
  *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}
q="--dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt \
--gt dataset/$D/groundtruth_test_${cls}_tau$TAU.txt --tau $TAU --k 10 --metric $M --seed 42"
mfin="--methods editann"; [ "$S" -gt 0 ] && mfin="--methods editann_ge --entry-k $S"
cs=""; [ "$R" -gt 0 ] && cs="--count-seed $R"
RA=$R; [ "$RA" -eq 0 ] && RA=64
n=0
if [ $stage = build ]; then
  for v in $VARIANTS; do
    vi=$I/${D}_T${T}_ell${ELL}_$v.idx
    ge=""; [ "$S" -gt 0 ] && ge="--ge-index $vi.ge.hnsw --ge-build-only 1"
    n=$((n + 1))
    scripts/common/run_job.sh build "${pre}_$(printf %02d $n)_ablbuild_${key}_$v" > /dev/null <<EOT
B=\$(scripts/common/build_at_commit.sh $commit)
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
    scripts/common/run_job.sh timing "${pre}_$(printf %02d $n)_abl_${key}_layout_$lay" > /dev/null <<EOT
B=\$(scripts/common/build_at_commit.sh $commit)
[ -s $out ] && { echo "exists: $out"; exit 0; }
\$B/editann_bench $q --load-index $IDX --use-certs 1 --count-filter 1 --nav-dist hnswlib $mfin $cs \\
  --edge-layout $lay --label editann --budget $BUD --warmup 1 --repeats 1 --threads 1 --tag ${key}_test_${cls}_tau${TAU}_abl_layout_$lay \\
  --out $out.tmp --manifest $out.build.txt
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
  jobs+=("orig|\$B/editann_bench $q --load-index $IDX --use-certs 1 --count-filter 1 --nav-dist hnswlib --methods editann --label editann_orig --budget \$BUD")
  jobs+=("seed|\$B/editann_bench $q --load-index $IDX --use-certs 1 --count-filter 1 --nav-dist hnswlib --methods editann --count-seed $RA --label editann_seed --budget \$BUD")
  jobs+=("entry|\$B/editann_bench $q --load-index $IDX --use-certs 1 --count-filter 1 --nav-dist hnswlib --methods editann_ge --entry-k 64 --label editann_entry --budget \$BUD")
  jobs+=("seed_entry|\$B/editann_bench $q --load-index $IDX --use-certs 1 --count-filter 1 --nav-dist hnswlib --methods editann_ge --entry-k 64 --count-seed $RA --label editann_seed_entry --budget \$BUD")
  for j in "${jobs[@]}"; do
    v=${j%%|*}; cmd=${j#*|}
    out=$O/${key}_$v.csv
    n=$((n + 1))
    scripts/common/run_job.sh timing "${pre}_$(printf %02d $n)_abl_${key}_$v" > /dev/null <<EOT
B=\$(scripts/common/build_at_commit.sh $commit)
BUD=$BUD
[ -s $out ] && { echo "exists: $out"; exit 0; }
$cmd --warmup 1 --repeats 1 --threads 1 --tag ${key}_test_${cls}_tau${TAU}_abl_$v --out $out.tmp --manifest $out.build.txt
mv $out.tmp $out
EOT
  done
fi
echo "queued $n 5.6 $stage jobs for $key (prefix ${pre}_)"
