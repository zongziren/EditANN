#!/usr/bin/env bash
# Section 5.5: index overhead (build queue, node 1; builds with 32 threads).
# One build-queue job per dataset key, every step a separate process so that VmHWM is per method:
#   ea       fresh EditANN build (final T, ell; R=20, certificates, knn 16 hnsw, seed 42) saved to
#            result/index/build_cost/, plus the global-entry sidecar when S > 0 (ge_build_s, ge_bytes);
#            CSV: build_s, bytes_* breakdown (dictionary, memberships, physical edges, edge labels,
#            certificates, short buckets), edges, label_incidences, vmhwm_build_kb
#   eaq      the final EditANN configuration on 100 test queries with the saved index (query VmHWM)
#   base0    the same process with only the exact scan (VmHWM of data + EditANN index; subtracted from
#            the baselines below, which run in a process that also loads the EditANN index)
#   pf       HNSW-PF graph (M=16, efc=200) built and saved to result/index/build_cost/, 100 queries;
#   pfq      the saved HNSW-PF graph loaded in a new process, 100 queries (query VmHWM)
#   edpre    ED-Pre; mh MinHash-LSH (b_max 512); cgk CGK-LSH (m grid, every truncation length)
# ACORN (scripts/run/acorn.sh build, 32 threads) and pgvector (scripts/run/pgvector.sh import, 31 parallel workers) come from their own logs.
# Usage: scripts/run/build_cost.sh <commit> <order prefix> <key>
# Output: result/build_cost/<key>_<step>.csv (+ .build.txt)
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
commit=$1; pre=$2; key=$3
cfg "$key"
cls=${CLS%% *}
O=result/build_cost; I=result/index/build_cost
mkdir -p $O $I
NI=$I/${D}_T${T}_ell${ELL}_R20_certs1_knnhnsw.idx
NH=$I/${D}_hnsw_M16_efc200.bin
q="--dataset dataset/$D --queries dataset/$D/query_test_$cls.txt --source-ids dataset/$D/source_ids_test_$cls.txt \
--gt dataset/$D/groundtruth_test_${cls}_tau$TAU.txt --tau $TAU --k 10 --metric $M --seed 42 --warmup 0 --repeats 1"
m="--methods editann"; ge=""
if [ "$S" -gt 0 ]; then m="--methods editann_ge --entry-k $S"; ge="--ge-index $NI.ge.hnsw"; fi
cs=""; [ "$R" -gt 0 ] && cs="--count-seed $R"
ea="--use-certs 1 --count-filter 1 --nav-dist hnswlib $m $cs --label editann"
CGKM=4,6,8,10,12,16,20,24,32,48,64,96,128,192,256,384,512
run() {  # <step> <args>
  echo "[ -s $O/${key}_$1.csv ] || { \$B/editann_bench $2 --tag ${key}_cost_$1 --out $O/${key}_$1.csv.tmp --manifest $O/${key}_$1.build.txt && mv $O/${key}_$1.csv.tmp $O/${key}_$1.csv; }"
}
cmds="$(run ea "$q --T $T --ell $ELL --R 20 --certs 1 --knn 16 --knn-method hnsw --threads 32 --save-index $NI $ge $ea --budget 1 --max-queries 1")"
cmds+=$'\n'"$(run eaq "$q --load-index $NI $ge $ea --budget 1,10,100,1000 --max-queries 100 --threads 1")"
cmds+=$'\n'"$(run base0 "$q --load-index $NI --methods exact --max-queries 100 --threads 1")"
cmds+=$'\n'"$(run pf "$q --load-index $NI --methods hnsw_pf --hnsw-index $NH --pf-budget 100,1000 --max-queries 100 --threads 32")"
cmds+=$'\n'"$(run pfq "$q --load-index $NI --methods hnsw_pf --hnsw-index $NH --pf-budget 100,1000 --max-queries 100 --threads 1")"
cmds+=$'\n'"$(run edpre "$q --load-index $NI --methods ed_pre --max-queries 100 --threads 32")"
cmds+=$'\n'"$(run mh "$q --load-index $NI --methods minhash_lsh --mh-b 1,512 --max-queries 100 --threads 32")"
for L in $CGKL; do cmds+=$'\n'"$(run cgkL$L "$q --load-index $NI --methods cgk_lsh --cgk-m $CGKM --cgk-L $L --max-queries 100 --threads 32")"; done
scripts/common/run_job.sh build "${pre}_cost_$key" > /dev/null <<EOT
B=\$(scripts/common/build_at_commit.sh $commit)
$cmds
echo "build cost $key done"
EOT
echo "queued 5.5 job for $key (prefix ${pre}_)"
