#!/usr/bin/env bash
# Build the exp/ tree of one git commit into exp/build_commits/<short-sha>/ (Release), so that
# every experiment binary can be rebuilt from source by its commit id.
# Usage: scripts/common/build_at_commit.sh [<commit>]   (default HEAD); prints the build directory.
# The source is exported with `git archive` (the working tree is not used), then configured
# and built; editann_tests is run and must report 0 failures.
# ACORN baselines: set ACORN_DIR to the patched official ACORN tree built as described in
# exp/third_party/acorn_patches/README (default exp/build/acorn_src when it exists).
# pgvector client: PG_DIR (default ~/opt/pg18, scripts/run/pgvector_setup.sh) when it exists.
set -euo pipefail
cd "$(dirname "$0")/../.."
c=$(git rev-parse --short "${1:-HEAD}")
out=exp/build_commits/$c
if [ -x "$out/editann_bench" ] && [ -f "$out/TESTS_OK" ]; then echo "$out"; exit 0; fi
mkdir -p "$out/src"
git archive "$c" exp | tar -x -C "$out/src"
ACORN_DIR=${ACORN_DIR:-$PWD/exp/build/acorn_src}
AC=(); [ -f "$ACORN_DIR/build/faiss/libfaiss.so" ] && AC=(-DEDITANN_ACORN_DIR="$ACORN_DIR")
# pgvector client (pgvector_bench): libpq of the PostgreSQL built by scripts/run/pgvector_setup.sh, when present
PG_DIR=${PG_DIR:-$HOME/opt/pg18}
[ -f "$PG_DIR/include/libpq-fe.h" ] && AC+=(-DEDITANN_PG_DIR="$PG_DIR")
cmake -B "$out" -S "$out/src/exp" -DCMAKE_BUILD_TYPE=Release "${AC[@]}" > "$out/cmake.log" 2>&1
cmake --build "$out" -j "${JOBS:-16}" >> "$out/cmake.log" 2>&1
"$out/editann_tests" > "$out/tests.log" 2>&1
tail -1 "$out/tests.log" | grep -q " 0 failures" || { echo "editann_tests failed for $c (see $out/tests.log)" >&2; exit 1; }
echo "$c $(date '+%F %T')" > "$out/TESTS_OK"
echo "$out"
