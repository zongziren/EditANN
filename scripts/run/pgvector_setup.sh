#!/usr/bin/env bash
# pgvector baseline (Section 5.2): build PostgreSQL + pgvector from source in the user's home (no sudo) and create a cluster.
# Versions: PostgreSQL 18.7 (latest minor of the newest major with explicit pgvector 0.8.x support),
# pgvector 0.8.7 (latest release; HNSW iterative scan since 0.8.0).
# Patch (exp/third_party/pgvector_setup/README.md): MAX_LEVENSHTEIN_STRLEN 255 -> 16384 in
# src/backend/utils/adt/levenshtein.c (the limit lives in core; fuzzystrmatch calls the core function),
# so that levenshtein_less_equal accepts the longest strings of all datasets (UniParc 7116 code points).
# Usage: scripts/run/pgvector_setup.sh   (run on node 1; PGHOME defaults to ~/opt/pg18)
set -euo pipefail
PGV=18.7; VEC=0.8.7
SRC=$HOME/opt/src; PGHOME=${PGHOME:-$HOME/opt/pg18}; PGDATA=${PGDATA:-$HOME/opt/pgdata18}
J=${JOBS:-16}
mkdir -p "$SRC"; cd "$SRC"
[ -s postgresql-$PGV.tar.bz2 ] || curl -sfO https://ftp.postgresql.org/pub/source/v$PGV/postgresql-$PGV.tar.bz2
curl -sf https://ftp.postgresql.org/pub/source/v$PGV/postgresql-$PGV.tar.bz2.sha256 | sha256sum -c -
[ -s pgvector-$VEC.tar.gz ] || curl -sfL -o pgvector-$VEC.tar.gz https://github.com/pgvector/pgvector/archive/refs/tags/v$VEC.tar.gz
# bison and flex (needed by the PostgreSQL 18 source build; not installed system-wide) -> ~/opt/tools
TOOLS=$HOME/opt/tools; export PATH=$TOOLS/bin:$PATH
if ! command -v bison > /dev/null; then
  [ -s bison-3.8.2.tar.xz ] || curl -sfO https://ftp.gnu.org/gnu/bison/bison-3.8.2.tar.xz
  echo "9bba0214ccf7f1079c5d59210045227bcf619519840ebfa80cd3849cff5a5bf2  bison-3.8.2.tar.xz" | sha256sum -c -
  rm -rf bison-3.8.2; tar xJf bison-3.8.2.tar.xz
  (cd bison-3.8.2 && ./configure --prefix="$TOOLS" > configure.log 2>&1 && make -j"$J" > make.log 2>&1 && make install > install.log 2>&1)
fi
if ! command -v flex > /dev/null; then
  [ -s flex-2.6.4.tar.gz ] || curl -sfLO https://github.com/westes/flex/releases/download/v2.6.4/flex-2.6.4.tar.gz
  echo "e87aae032bf07c26f85ac0ed3250998c37621d95f8bd748b31f15b33c45ee995  flex-2.6.4.tar.gz" | sha256sum -c -
  rm -rf flex-2.6.4; tar xzf flex-2.6.4.tar.gz
  (cd flex-2.6.4 && ./configure --prefix="$TOOLS" > configure.log 2>&1 && make -j"$J" > make.log 2>&1 && make install > install.log 2>&1)
fi
bison --version | head -1; flex --version
rm -rf postgresql-$PGV pgvector-$VEC
tar xjf postgresql-$PGV.tar.bz2; tar xzf pgvector-$VEC.tar.gz
sed -i 's/^#define MAX_LEVENSHTEIN_STRLEN\t\t255$/#define MAX_LEVENSHTEIN_STRLEN\t\t16384/' postgresql-$PGV/src/backend/utils/adt/levenshtein.c
grep -q 'MAX_LEVENSHTEIN_STRLEN		16384' postgresql-$PGV/src/backend/utils/adt/levenshtein.c || { echo "patch failed" >&2; exit 1; }
cd postgresql-$PGV
./configure --prefix="$PGHOME" --without-readline --without-icu CFLAGS="-O2" > configure.log 2>&1
make -j"$J" > make.log 2>&1
make install > install.log 2>&1
for c in fuzzystrmatch pg_prewarm; do make -C contrib/$c -j"$J" install > /dev/null; done
cd "$SRC/pgvector-$VEC"
make PG_CONFIG="$PGHOME/bin/pg_config" -j"$J" > make.log 2>&1
make PG_CONFIG="$PGHOME/bin/pg_config" install > install.log 2>&1
if [ ! -s "$PGDATA/PG_VERSION" ]; then
  "$PGHOME/bin/initdb" -D "$PGDATA" -U "$USER" --encoding=UTF8 --locale=C > "$SRC/initdb.log" 2>&1
fi
"$PGHOME/bin/postgres" --version
echo "pgvector $VEC installed: $(ls "$PGHOME"/share/postgresql/extension/vector--$VEC*.sql 2>/dev/null | head -1)"
echo "setup done"
