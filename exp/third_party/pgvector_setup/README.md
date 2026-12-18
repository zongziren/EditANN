# pgvector baseline setup

The pgvector baseline runs PostgreSQL with the pgvector extension and the fuzzystrmatch contrib module,
all built from source in the user's home directory (no root access needed).

## Versions

| component | version | source |
|---|---|---|
| PostgreSQL | 18.7 | https://ftp.postgresql.org/pub/source/v18.7/postgresql-18.7.tar.bz2 (sha256 checked against the published .sha256) |
| pgvector | 0.8.7 | https://github.com/pgvector/pgvector/archive/refs/tags/v0.8.7.tar.gz |
| bison (build tool) | 3.8.2 | https://ftp.gnu.org/gnu/bison/bison-3.8.2.tar.xz |
| flex (build tool) | 2.6.4 | https://github.com/westes/flex/releases/download/v2.6.4/flex-2.6.4.tar.gz |

PostgreSQL 18.7 is the latest minor release of the newest major version that pgvector 0.8.x lists as
supported. pgvector 0.8.7 is the latest release; HNSW iterative index scans exist since 0.8.0.

## Patch

`MAX_LEVENSHTEIN_STRLEN` is raised from 255 to 16384 characters in
`src/backend/utils/adt/levenshtein.c`. The limit lives in the core server (fuzzystrmatch's
`levenshtein_less_equal` calls the core function), so the server is rebuilt with the patch; fuzzystrmatch
is then built against it. The longest database string over all datasets has 7116 code points
(uniparc_ecoli_1m); the default limit would make `levenshtein_less_equal` raise an error on those rows.
No other change; the distance is computed on characters (multibyte-aware), as in the other methods.

## Build and cluster

`scripts/run/pgvector_setup.sh` downloads, patches, configures (`--without-readline --without-icu`),
builds and installs into `~/opt/pg18`, installs fuzzystrmatch and pg_prewarm, builds pgvector against it,
and runs `initdb` (UTF8, locale C) for `~/opt/pgdata18`.

`scripts/run/pgvector.sh` starts/stops the server (socket only, port 55432) and imports a dataset
(`scripts/run/pgvector_copy.py` streams `id, s, v` rows to COPY; HNSW index with pgvector defaults m=16,
ef_construction=64, `vector_cosine_ops` or `vector_l2_ops` as the dataset's metric).

## Query client

`exp/src/apps/pgvector_bench.cpp` (built when CMake gets `-DEDITANN_PG_DIR=~/opt/pg18`;
`scripts/common/build_at_commit.sh` passes it when the installation exists): one libpq connection, one
prepared statement

    WITH c AS MATERIALIZED (SELECT id, v <op> $1::vector AS d FROM t
                            WHERE id <> $2 AND levenshtein_less_equal(s, $3, $4) <= $4
                            ORDER BY v <op> $1::vector LIMIT $5)
    SELECT id FROM c ORDER BY d, id

with `hnsw.iterative_scan = relaxed_order`, `enable_seqscan = off`, `enable_bitmapscan = off`, and a sweep
over `hnsw.ef_search` x `hnsw.max_scan_tuples`. Returned ids are checked with the shared `evaluate()`
(edit distance against the dataset strings; invalid must be 0) and recall uses the shared ground truth.

## U+0000 in strings

PostgreSQL `text` cannot hold U+0000, and libpq parameters end at the first NUL byte. Two BGL strings
and 21 BGL queries contain U+0000 (no other dataset does). `scripts/run/pgvector_copy.py` writes U+0000 as
U+E000 and `pgvector_bench` sends query strings with the same mapping; both stop if U+E000 already occurs
in a string, so the mapping is one-to-one and every edit distance is unchanged. Answers are still checked
against the original dataset strings.
