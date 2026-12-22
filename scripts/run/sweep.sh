#!/usr/bin/env bash
# Parameter sweep (Section 5.6) (build parameters; one factor at a time around the final index of a
# representative dataset: T, ell, R = 20, alpha 1.2, knn 16, passes 10, lambda_g/b/f/c = 1/1/0.25/1).
# Navigation degree R comes from the 5.6 variants (skel = 0, R5, R10, R40; main = 20); the budget B is the
# x of every curve.
#   T<t>      T in {T-1 (if >= tau), T+1, T+2}, same ell
#   ell<l>    ell in {0.5, 0.75, 1.25, 1.5} x ell (rounded, >= 2), same T
#   knn<x>    scaffold neighbours 8, 32
#   a<x>      alpha 1.0, 1.4
#   p<x>      optimization passes 1, 3, 20
#   lg/lb/lf/lc<x>   one objective coefficient changed: lambda_g, lambda_b, lambda_c in {0.5, 2}, lambda_f in {0.1, 1}
#   build  (build jobs, 32 threads): index (+ global-entry sidecar when S > 0) in
#          result/index/sweep/; manifest has the group-size / component distribution.
#   time   (timing jobs): final query configuration on the first 1000 test queries
#          at the selected tau, warmup 1, repeats 1.
# Usage: [VARIANTS="..."] scripts/run/sweep.sh <key> <build|time>
# Output: result/sweep/<key>_<variant>.csv (+ _build.csv / _build.txt, pq/ per-query file)
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
key=$1; stage=$2
cfg "$key"
cls=$CLS
O=result/sweep; I=result/index/sweep
mkdir -p $O/pq $I
BUD=1,2,3,5,10,20,50,100,200,500,1000,2000,5000,10000,20000
tl=""; [ $((T - 1)) -ge $TAU ] && tl="T$((T - 1))"
el=$(for f in 0.5 0.75 1.25 1.5; do LC_ALL=C awk -v l=$ELL -v f=$f 'BEGIN{x=int(l*f+0.5); if(x<2)x=2; if(x!=l)print "ell"x}'; done | sort -u -V | tr '\n' ' ')
VARIANTS=${VARIANTS:-"$tl T$((T + 1)) T$((T + 2)) $el knn8 knn32 a1.0 a1.4 p1 p3 p20 lg0.5 lg2 lb0.5 lb2 lf0.1 lf1 lc0.5 lc2"}
geom() {  # variant -> "T ell"
  case $1 in T*) echo "${1#T} $ELL" ;; ell*) echo "$T ${1#ell}" ;; *) echo "$T $ELL" ;; esac
}
opt() {
  case $1 in
  T*|ell*) echo "" ;; knn*) echo "--knn ${1#knn}" ;; a*) echo "--alpha ${1#a}" ;; p*) echo "--passes ${1#p}" ;;
  lg*) echo "--lambda-g ${1#lg}" ;; lb*) echo "--lambda-b ${1#lb}" ;; lf*) echo "--lambda-f ${1#lf}" ;;
  lc*) echo "--lambda-c ${1#lc}" ;; *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}
mfin="--methods editann"; [ "$S" -gt 0 ] && mfin="--methods editann_ge --entry-k $S"
cs=""; [ "$RHO" -gt 0 ] && cs="--count-seed $RHO"
n=0
for v in $VARIANTS; do
  read -r t l <<< "$(geom $v)"
  vi=$I/${D}_T${t}_ell${l}_$v.idx
  n=$((n + 1))
  if [ $stage = build ]; then
    ge=""; [ "$S" -gt 0 ] && ge="--ge-index $vi.ge.hnsw --ge-build-only 1"
    knn="--knn 16"; case $v in knn*) knn="" ;; esac
    scripts/common/run_job.sh build "sweepbuild_${key}_$v" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
[ -s $vi ] && [ -z "$ge" -o -s $vi.ge.hnsw.meta ] && { echo "exists: $vi"; exit 0; }
\$B/editann_bench --dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --metric $M --T $t --ell $l --R 20 $(opt $v) \
  --certs 1 $knn --knn-method hnsw --seed 42 --threads 32 --save-index $vi $ge --max-queries 1 --methods editann \
  --budget 1 --warmup 0 --repeats 1 --tag ${key}_sweep_${v}_build --manifest $O/${key}_${v}_build.txt --out $O/${key}_${v}_build.csv
EOT
  else
    ge=""; [ "$S" -gt 0 ] && ge="--ge-index $vi.ge.hnsw"
    out=$O/${key}_$v.csv
    scripts/common/run_job.sh timing "sweep_${key}_$v" > /dev/null <<EOT
B=$BIN; [ -x \$B/editann_bench ] || { echo "missing \$B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
if [ -s $out ]; then grep -q "_test_${cls}_tau" $out && { echo "exists: $out"; exit 0; }
  echo "$out holds results of another query set (expected $cls): move it away" >&2; exit 1; fi
[ -s $vi ] || { echo "missing index $vi" >&2; exit 1; }
\$B/editann_bench --dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt \
  --gt dataset/$D/groundtruth_test_${cls}_tau$TAU.txt --tau $TAU --k 10 --metric $M --seed 42 --load-index $vi $ge \
  --use-certs 1 --count-filter 1 --nav-dist hnswlib $mfin $cs --label editann --budget $BUD --warmup 1 --repeats 1 --threads 1 \
  --tag ${key}_test_${cls}_tau${TAU}_sweep_$v --out $out.tmp --manifest $out.build.txt --per-query-out $O/pq/${key}_$v.csv.tmp
mv $O/pq/${key}_$v.csv.tmp $O/pq/${key}_$v.csv
mv $out.tmp $out
EOT
  fi
done
echo "ran $n sweep $stage jobs for $key: $VARIANTS"
