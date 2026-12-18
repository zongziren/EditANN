#!/usr/bin/env bash
# ACORN baselines (Section 5.2): ACORN tuning.
#   build: queue one node-1 build job per variant (ACORN-1: M=32, M_beta=64; ACORN-gamma: M=32, M_beta=32,
#          gamma in GAMMAS), 32 threads; index files result/index/acorn/<D>_M32_<variant>.acorn_{1,gamma}.
#          A memory estimate n*M*gamma*4 bytes + vectors is printed; variants estimated above 60 GB are skipped.
#   time:  queue one node-0 timing job per variant: first 300 val queries of the selected (class, tau),
#          efSearch grid EFS, warmup 0, repeats 1 (as the B3 validation runs).
#   test:  (main comparison) queue one node-0 timing job per (variant, query class): the test queries of both classes at the
#          selected tau (first MQ, default 1000), efSearch grid EFS, warmup 1, repeats 3; output
#          result/main/<key>_test_<cls>_tau<t>_acorn1.csv (ACORN-1) / _acorn.csv (ACORN-gamma).
# Usage: [GAMMAS="12 80 256"] [VARIANTS="one g12 ..." (overrides GAMMAS)] [EFS=16,...] [MQ=1000]
#        scripts/run/acorn.sh <commit> <order prefix> <key> <build|time|test>
# Output: result/acorn/<key>_val_<cls>_tau<t>_<variant>.csv (+ .build.txt)
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
commit=$1; pre=$2; key=$3; stage=$4
cfg "$key"
GAMMAS=${GAMMAS:-"12 80 256"}
EFS=${EFS:-16,32,64,128,256,512,1024,2048,4096,8192}
MQ=${MQ:-1000}
A=result/index/acorn; O=result/acorn
mkdir -p $A $O
cls=${CLS%% *}
dim=$(od -An -t d4 -N4 dataset/$D/vectors.fvecs | tr -d " ")
n=0
for v in ${VARIANTS:-one $(for g in $GAMMAS; do echo g$g; done)}; do
  if [ $v = one ]; then meth=acorn_1; opt=""; g=1; mb=64; else meth=acorn_gamma; g=${v#g}; opt="--acorn-gamma $g --acorn-mbeta 32"; mb=32; fi
  nn=$(wc -l < dataset/$D/strings.txt)
  est=$(( (nn * 32 * (g > 1 ? g : 2) * 4 + nn * dim * 4) / 1000000000 ))
  if [ $est -gt 60 ]; then echo "skip $key $v: estimated ${est} GB > 60 GB"; continue; fi
  P=$A/${D}_M32_$v
  name=${key}_val_${cls}_tau${TAU}_$v
  out=$O/$name.csv
  common="--dataset dataset/$D --queries dataset/$D/query_val_$cls.txt --source-ids dataset/$D/source_ids_val_$cls.txt \
--gt dataset/$D/groundtruth_val_${cls}_tau$TAU.txt --tau $TAU --k 10 --metric $M --load-index $IDX --methods $meth $opt --acorn-index $P"
  n=$((n + 1))
  if [ $stage = build ]; then
    scripts/common/run_job.sh build "${pre}_$(printf %02d $n)_acorn_build_${key}_$v" > /dev/null <<EOT
B=\$(scripts/common/build_at_commit.sh $commit)
echo "estimated memory ${est} GB (n=$nn, M=32, gamma=$g, M_beta=$mb, dim=$dim)"
[ -s $P.$meth ] && { echo "exists: $P.$meth"; exit 0; }
\$B/editann_bench $common --threads 32 --acorn-ef 16 --max-queries 1 --warmup 0 --repeats 1 \
  --tag ${name}_build --out $O/${name}_build.csv --manifest $O/${name}_build.txt
EOT
  elif [ $stage = test ]; then
    n=$((n - 1))
    part=acorn; [ $v = one ] && part=acorn1
    sfx=""; [ $MQ -lt 1000 ] && sfx=_q$MQ
    for c in $CLS; do
      n=$((n + 1))
      to=result/main/${key}_test_${c}_tau${TAU}_$part.csv
      scripts/common/run_job.sh timing "${pre}_$(printf %02d $n)_mainacorn_${key}_test_${c}_tau${TAU}_$v" > /dev/null <<EOT
B=\$(scripts/common/build_at_commit.sh $commit)
[ -s $to ] && { echo "exists: $to"; exit 0; }
[ -s $P.$meth ] || { echo "missing index $P.$meth" >&2; exit 1; }
\$B/editann_bench --dataset dataset/$D --queries dataset/$D/query_test_$c.txt --source-ids dataset/$D/source_ids_test_$c.txt \\
  --gt dataset/$D/groundtruth_test_${c}_tau$TAU.txt --tau $TAU --k 10 --metric $M --load-index $IDX --methods $meth $opt \\
  --acorn-index $P --threads 1 --acorn-ef $EFS --max-queries $MQ --warmup 1 --repeats 3 --seed 42 \\
  --tag ${key}_test_${c}_tau${TAU}_${v}$sfx --out $to.tmp --manifest $to.build.txt
mv $to.tmp $to
EOT
    done
  else
    scripts/common/run_job.sh timing "${pre}_$(printf %02d $n)_acorn_val_${key}_$v" > /dev/null <<EOT
B=\$(scripts/common/build_at_commit.sh $commit)
[ -s $out ] && { echo "exists: $out"; exit 0; }
[ -s $P.$meth ] || { echo "missing index $P.$meth" >&2; exit 1; }
\$B/editann_bench $common --threads 1 --acorn-ef $EFS --max-queries 300 --warmup 0 --repeats 1 --seed 42 \
  --tag $name --out $out.tmp --manifest $out.build.txt
mv $out.tmp $out
EOT
  fi
done
echo "queued $n ACORN $stage jobs for $key (prefix ${pre}_)"
