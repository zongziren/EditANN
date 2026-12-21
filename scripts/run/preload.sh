#!/usr/bin/env bash
# Per-query P_Q (total postings of the active groups) on the final index of one dataset, for the share of
# preloaded queries reported in Sections 5.2 and 5.6: preloading runs iff tau <= T and (B = inf or P_Q <= RHO B)
# (exp/include/query.h, tested in editann_tests). No search, no timing; runs directly (not as a queued job).
# Usage: scripts/run/preload.sh <key>
# Output: result/preload/<key>_test_<cls>.csv
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
key=$1
cfg "$key"
[ -x $BIN/editann_bench ] || { echo "missing $BIN/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
O=result/preload
mkdir -p $O
out=$O/${key}_test_$CLS.csv
[ -s "$out" ] && { echo "exists: $out"; exit 0; }
$BIN/editann_bench --dataset dataset/$D --queries dataset/$D/query_test_$CLS.txt --metric $M --load-index $IDX \
  --tag ${key}_test_$CLS --postings-out $out.tmp --manifest $out.build.txt
mv $out.tmp $out
echo "done: $out"
