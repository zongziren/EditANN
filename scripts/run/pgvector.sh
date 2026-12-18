#!/usr/bin/env bash
# pgvector baseline (Section 5.2): pgvector baseline (PostgreSQL 18.7 + pgvector 0.8.7 from scripts/run/pgvector_setup.sh).
#   start <shared_buffers>   start the server (bound to the caller's NUMA node: the queue runner's numactl)
#   stop                     stop the server
#   import <key>             table t_<key>(id, s, v) from dataset/<D> (scripts/run/pgvector_copy.py), HNSW index with
#                            pgvector defaults (m=16, ef_construction=64; vector_cosine_ops or vector_l2_ops),
#                            32 parallel build processes (leader + 31 workers); writes result/pgvector/<key>_import.txt
#                            (load time, index build time, table and index sizes)
# One cluster (PGDATA ~/opt/pgdata18), socket in ~/opt/pgrun, port 55432. The server is always started by
# the job that uses it and stopped at its end, so a node-1 job and a node-0 job never share a server.
# Usage: scripts/run/pgvector.sh start 48GB | stop | import <key>
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common/config.sh
PGHOME=${PGHOME:-$HOME/opt/pg18}; PGDATA=${PGDATA:-$HOME/opt/pgdata18}; SOCK=$HOME/opt/pgrun; PORT=55432
export PATH=$PGHOME/bin:$PATH LC_ALL=C
mkdir -p "$SOCK" result/pgvector
PSQL=(psql -h "$SOCK" -p $PORT -d editann -v ON_ERROR_STOP=1 -X -q)
case $1 in
start)
  pg_ctl -D "$PGDATA" status > /dev/null 2>&1 && { echo "server already running" >&2; exit 1; }
  pg_ctl -D "$PGDATA" -l result/pgvector/server.log -w -t 600 start -o "-p $PORT -k $SOCK -c listen_addresses='' \
-c shared_buffers=$2 -c max_parallel_maintenance_workers=31 -c max_worker_processes=40 -c max_parallel_workers=32 \
-c maintenance_work_mem=32GB -c work_mem=256MB -c max_wal_size=20GB -c checkpoint_timeout=30min \
-c shared_preload_libraries=pg_prewarm -c pg_prewarm.autoprewarm=off -c jit=off"
  psql -h "$SOCK" -p $PORT -d postgres -X -q -tAc "SELECT 1 FROM pg_database WHERE datname='editann'" | grep -q 1 \
    || createdb -h "$SOCK" -p $PORT editann
  "${PSQL[@]}" -c "CREATE EXTENSION IF NOT EXISTS vector" -c "CREATE EXTENSION IF NOT EXISTS fuzzystrmatch" -c "CREATE EXTENSION IF NOT EXISTS pg_prewarm"
  ;;
stop)
  pg_ctl -D "$PGDATA" -w -t 600 stop -m fast ;;
import)
  cfg "$2"; t=t_$2; f=result/pgvector/$2_import.txt
  dim=$(od -An -t d4 -N4 dataset/$D/vectors.fvecs | tr -d " ")
  ops=vector_l2_ops; [ $M = cosine ] && ops=vector_cosine_ops
  "${PSQL[@]}" -c "DROP TABLE IF EXISTS $t" -c "CREATE TABLE $t (id bigint NOT NULL, s text NOT NULL, v vector($dim) NOT NULL);"
  t0=$(date +%s.%N)
  python3 scripts/run/pgvector_copy.py dataset/$D | "${PSQL[@]}" -c "COPY $t (id, s, v) FROM STDIN"
  t1=$(date +%s.%N)
  "${PSQL[@]}" -c "ALTER TABLE $t SET (parallel_workers = 31)" -c "VACUUM ANALYZE $t"
  t2=$(date +%s.%N)
  "${PSQL[@]}" -c "SET maintenance_work_mem = '32GB'" -c "SET max_parallel_maintenance_workers = 31" -c "CREATE INDEX ${t}_hnsw ON $t USING hnsw (v $ops) WITH (m = 16, ef_construction = 64);"
  t3=$(date +%s.%N)
  "${PSQL[@]}" -c "ANALYZE $t;"
  {
    echo "dataset=$D key=$2 table=$t dim=$dim opclass=$ops m=16 ef_construction=64 parallel_maintenance_workers=31"
    echo "rows=$("${PSQL[@]}" -tAc "SELECT count(*) FROM $t")"
    echo "load_seconds=$(LC_ALL=C awk "BEGIN{print $t1 - $t0}")"
    echo "vacuum_analyze_seconds=$(LC_ALL=C awk "BEGIN{print $t2 - $t1}")"
    echo "index_build_seconds=$(LC_ALL=C awk "BEGIN{print $t3 - $t2}")"
    echo "table_bytes=$("${PSQL[@]}" -tAc "SELECT pg_table_size('$t')")"
    echo "index_bytes=$("${PSQL[@]}" -tAc "SELECT pg_relation_size('${t}_hnsw')")"
    echo "server=$("${PSQL[@]}" -tAc "SHOW server_version") pgvector=$("${PSQL[@]}" -tAc "SELECT extversion FROM pg_extension WHERE extname='vector'")"
  } | tee "$f"
  ;;
*) echo "usage: $0 start <shared_buffers> | stop | import <key>" >&2; exit 1 ;;
esac
