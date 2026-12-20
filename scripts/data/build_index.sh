#!/usr/bin/env bash
# Build the EditANN index of one paper dataset with its final configuration (scripts/common/config.sh):
# T and ell of the dataset, R = 20, alpha = 1.2, edge certificates, scaffold of 16 approximate nearest
# neighbours (HNSW), seed 42, and the global-entry HNSW over the long objects (used when S > 0).
# The HNSW-PF index of the baseline is built and saved by its first run (scripts/run/main.sh pf).
# Output: $IDX (+ .ge.hnsw*) and result/index/manifest/<dataset>_T<T>_ell<ell>.build.txt
# Usage: scripts/data/build_index.sh <key> [threads=16]
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
key=$1; TH=${2:-16}; cfg "$key"
B=$BIN; [ -x $B/editann_bench ] || { echo "missing $B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
mkdir -p "$(dirname "$IDX")" result/index/manifest
q=$(ls dataset/$D/query_val_*.txt | head -1)
[ -s "$IDX.ge.hnsw.meta" ] || $B/editann_bench --dataset dataset/$D --queries "$q" --metric $M --T $T --ell $ELL \
  --R 20 --certs 1 --knn 16 --knn-method hnsw --seed 42 --threads $TH --save-index "$IDX" --ge-index "$IDX.ge.hnsw" \
  --ge-build-only 1 --manifest result/index/manifest/${D}_T${T}_ell${ELL}.build.txt --tag ${key}_T${T}_ell${ELL}_build > /dev/null
echo "index ready: $IDX"
