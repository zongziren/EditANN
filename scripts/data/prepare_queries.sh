#!/usr/bin/env bash
# Queries and ground truth of one paper dataset (run after the dataset files exist, see dataset/README.md).
#   1. val/test queries (1000 + 1000, seeds 101 / 202) with scripts/data/make_queries.py:
#        ssh, uniprot, proteingym: --query noise, e ~ U{0..3} edits
#        oas: e ~ U{1..8}, gg2: e ~ U{1..12}; insertion/deletion/substitution weights 0.1/0.1/0.8
#        bgl: --query heldout; sift, gist: --query heldout_string (validation queries)
#      sift, gist: test queries heldout_vector, the strings of heldout_string with the official query vectors
#      (scripts/data/make_heldout_vector_queries.py; QUERY_FVECS, default dataset/<key>/<key>/<key>_query.fvecs
#      of the TEXMEX archive, see the dataset's README.md)
#   2. proteingym, oas, gg2: the query vector is re-embedded from the edited string (query set
#      noise_reembed, scripts/data/reembed_noise_queries.py with the dataset's own embed.py; EMBED_PYTHON =
#      the Python environment of that model)
#   3. ssh, uniprot, oas, sift: the four edit-operation query sets of Section 5.3 (scripts/data/make_op_queries.py;
#      on SIFT with the official query vectors, scripts/data/make_ophv_queries.py)
#   4. ground truth (generate_groundtruth, k = 10, the dataset's metric, 5 queries checked against the
#      independent oracle) for val and test at the default tau, and for test at every tau of the tau study.
# Usage: [PYTHON=python3] [EMBED_PYTHON=...] [QUERY_FVECS=...] scripts/data/prepare_queries.sh <key>
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
key=$1; cfg "$key"
PY=${PYTHON:-python3}
B=$BIN; [ -x $B/editann_bench ] || { echo "missing $B/editann_bench: build exp/ first (README.md) or set EDITANN_BIN" >&2; exit 1; }
DD=dataset/$D
case $key in
  ssh|proteingym|uniprot) base=noise; MQ="--max-edits 3" ;;
  oas) base=noise; MQ="--max-edits 8 --min-edits 1 --op-weights 0.1,0.1,0.8" ;;
  gg2) base=noise; MQ="--max-edits 12 --min-edits 1 --op-weights 0.1,0.1,0.8" ;;
  bgl) base=heldout; MQ="" ;;
  sift|gist) base=heldout_string; MQ="" ;;
  *) echo "no query settings for $key" >&2; exit 1 ;;
esac
case $key in  # tau values of the tau study (Section 5.3) and the largest edit count of the operation sets
  ssh) TAUS="1 2 3"; OPMAX=3 ;; uniprot) TAUS="2 3 5 8 10"; OPMAX=10 ;; oas) TAUS="2 4 6 8"; OPMAX=8 ;;
  sift) TAUS="1 2 3"; OPMAX=3 ;; *) TAUS=$TAU; OPMAX=0 ;;
esac
[ -s $DD/query_test_$base.txt ] || $PY scripts/data/make_queries.py --query $base $MQ --dataset $DD --n-val 1000 \
  --n-test 1000 --seed-val 101 --seed-test 202
case $key in proteingym|oas|gg2)
  [ -s $DD/query_test_noise_reembed.txt ] || $PY scripts/data/reembed_noise_queries.py --dataset $DD \
    --python "${EMBED_PYTHON:-$PY}" --work result/reembed/$key --procs 4 --threads 8 ;;
esac
case $key in sift|gist)
  [ -s $DD/query_test_heldout_vector.txt ] || $PY scripts/data/make_heldout_vector_queries.py --dataset $DD \
    --vectors "${QUERY_FVECS:-dataset/$key/$key/${key}_query.fvecs}" ;;
esac
gt() {  # <split> <class> <tau>
  local g=$DD/groundtruth_$1_$2_tau$3.txt
  [ -s $g ] || { $B/generate_groundtruth --vectors $DD/vectors.fvecs --strings $DD/strings.txt \
    --queries $DD/query_$1_$2.txt --source-ids $DD/source_ids_$1_$2.txt --tau $3 --k 10 --metric $M \
    --check-oracle 5 --out $g.tmp && mv $g.tmp $g; }
}
gt val $VCLS $TAU
for t in $TAUS; do gt test $CLS $t; done
if [ "$OPMAX" -gt 0 ]; then
  [ -s $DD/query_test_opmix.txt ] || $PY scripts/data/make_op_queries.py --dataset $DD --query $base --max-edits $OPMAX
  [ "$CLS" = heldout_vector ] && { [ -s $DD/query_test_ophvmix.txt ] || $PY scripts/data/make_ophv_queries.py --dataset $DD; }
  for c in $OPS; do for t in $TAUS; do gt test $c $t; done; done
fi
echo "queries and ground truth ready for $key ($DD)"
