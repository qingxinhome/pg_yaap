#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

detect_default_jobs() {
  local cpus
  cpus=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
  if ((cpus > 8)); then
    echo 8
  elif ((cpus < 1)); then
    echo 1
  else
    echo "$cpus"
  fi
}

SF="${TPCH_SF:-1}"
DB_NAME="${PGDATABASE:-tpch}"
PG_HOST="${PGHOST:-/var/run/postgresql}"
PG_PORT="${PGPORT:-5432}"
PG_USER="${PGUSER:-${POSTGRES_USER:-postgres}}"
JOBS="${LOAD_JOBS:-$(detect_default_jobs)}"
FORCE=0
SKIP_ANALYZE=0

usage() {
  cat <<'EOF'
Usage: pg_yaap_load_tpch [options]

Stream TPC-H CSV data from tpcgen-cli directly into PostgreSQL native heap tables
(zero intermediate DuckDB/CSV/Parquet staging files).

Options:
  --sf <N>               TPC-H scale factor (default: 1; supports e.g. 0.01, 0.1, 1, 10)
  --db <name>            Target PostgreSQL database (default: tpch)
  --host <host>          PostgreSQL host / socket dir (default: /var/run/postgresql)
  --port <port>          PostgreSQL port (default: 5432)
  --user <user>          PostgreSQL user (default: postgres)
  --jobs <N>             Parallel COPY / tpcgen-cli worker streams (default: min(nproc, 8))
  --force                Drop/recreate TPC-H tables even if already loaded at same SF
  --skip-analyze         Skip VACUUM ANALYZE after loading
  --work-dir <dir>       Deprecated no-op (streaming uses no temporary staging files)
  --keep-duckdb <path>   Deprecated no-op (DuckDB CLI replaced by tpcgen-cli)
  -h, --help             Show this help message
EOF
}

while (($#)); do
  case "$1" in
    --sf)           SF="${2:?--sf requires a value}"; shift 2 ;;
    --db)           DB_NAME="${2:?--db requires a value}"; shift 2 ;;
    --host)         PG_HOST="${2:?--host requires a value}"; shift 2 ;;
    --port)         PG_PORT="${2:?--port requires a value}"; shift 2 ;;
    --user)         PG_USER="${2:?--user requires a value}"; shift 2 ;;
    --jobs)         JOBS="${2:?--jobs requires a value}"; shift 2 ;;
    --work-dir)
      echo "[tpch] Note: --work-dir is ignored (tpcgen-cli streams directly via pipe with zero staging files)." >&2
      shift 2
      ;;
    --keep-duckdb)
      echo "[tpch] Warning: --keep-duckdb is deprecated and ignored (DuckDB CLI was replaced by tpcgen-cli)." >&2
      shift 2
      ;;
    --force)        FORCE=1; shift ;;
    --skip-analyze) SKIP_ANALYZE=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v tpcgen-cli >/dev/null || { echo "tpcgen-cli not found in PATH" >&2; exit 1; }
command -v psql >/dev/null || { echo "psql not found in PATH" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 not found in PATH" >&2; exit 1; }
if [[ "$SKIP_ANALYZE" -eq 0 ]]; then
  command -v vacuumdb >/dev/null || { echo "vacuumdb not found in PATH" >&2; exit 1; }
fi

if [[ ! "$SF" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "Invalid scale factor: $SF" >&2
  exit 2
fi

if [[ ! "$JOBS" =~ ^[0-9]+$ ]] || ((JOBS < 1)); then
  echo "Invalid --jobs value: $JOBS (expected positive integer)" >&2
  exit 2
fi

PSQL_ADMIN=(psql -X -v ON_ERROR_STOP=1 -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d postgres)
PSQL_DB=(psql -X -v ON_ERROR_STOP=1 -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d "$DB_NAME")

# Create database if missing
db_exists=$("${PSQL_ADMIN[@]}" -q -At -v db="$DB_NAME" <<'SQL'
SET pg_yaap.enabled = off;
SELECT 1 FROM pg_database WHERE datname = :'db';
SQL
)
db_exists=$(printf '%s\n' "$db_exists" | tail -n1)
if [[ "$db_exists" != "1" ]]; then
  echo "[tpch] Creating database '${DB_NAME}'..."
  "${PSQL_ADMIN[@]}" -c "CREATE DATABASE \"${DB_NAME//\"/\"\"}\";"
fi

"${PSQL_DB[@]}" -c "CREATE EXTENSION IF NOT EXISTS pg_yaap;" >/dev/null

# Check if already loaded at requested SF
if [[ "$FORCE" -eq 0 ]]; then
  has_meta=$("${PSQL_DB[@]}" -q -At <<'SQL' 2>/dev/null || echo "f"
SET pg_yaap.enabled = off;
SELECT (to_regclass('public._yaap_tpch_meta') IS NOT NULL AND to_regclass('public.lineitem') IS NOT NULL);
SQL
)
  has_meta=$(printf '%s\n' "$has_meta" | tail -n1)
  loaded_sf=""
  if [[ "$has_meta" == "t" ]]; then
    loaded_sf=$("${PSQL_DB[@]}" -q -At <<'SQL' 2>/dev/null || true
SET pg_yaap.enabled = off;
SELECT COALESCE((SELECT sf FROM _yaap_tpch_meta WHERE id = 1), '');
SQL
)
    loaded_sf=$(printf '%s\n' "$loaded_sf" | tail -n1)
  fi
  if [[ "$loaded_sf" == "$SF" ]]; then
    has_rows=$("${PSQL_DB[@]}" -q -At <<'SQL' 2>/dev/null || echo "0"
SET pg_yaap.enabled = off;
SELECT count(*) FROM (SELECT 1 FROM lineitem LIMIT 1) t;
SQL
)
    has_rows=$(printf '%s\n' "$has_rows" | tail -n1)
    if [[ "$has_rows" == "1" ]]; then
      echo "[tpch] Database '${DB_NAME}' already loaded with TPC-H SF=${SF} (pass --force to reload)."
      exit 0
    fi
  fi
fi

t_start=$(date +%s)
echo "[tpch] Creating PostgreSQL TPC-H tables in '${DB_NAME}'..."
"${PSQL_DB[@]}" -f "${script_dir}/schema.sql" >/dev/null

echo "[tpch] Streaming TPC-H SF=${SF} via $(tpcgen-cli --version) into '${DB_NAME}' (jobs=${JOBS})..."

python3 - "$SF" "$DB_NAME" "$PG_HOST" "$PG_PORT" "$PG_USER" "$JOBS" <<'PYEOF'
import concurrent.futures
import os
import subprocess
import sys
import threading
import time

sf = sys.argv[1]
db_name = sys.argv[2]
pg_host = sys.argv[3]
pg_port = sys.argv[4]
pg_user = sys.argv[5]
jobs = int(sys.argv[6])

sf_val = float(sf)
cpus = os.cpu_count() or 4
tpcgen_threads = max(1, cpus // jobs)

# Ordered largest-first to maximize parallel overlap and avoid a late tail.
tables = [
    ("lineitem", True),
    ("orders", True),
    ("partsupp", True),
    ("customer", True),
    ("part", True),
    ("supplier", False),
    ("nation", False),
    ("region", False),
]

shard_eligible = jobs > 1 and sf_val >= 1.0
tasks = []
table_meta = {}

for tbl, can_shard in tables:
    parts = jobs if (shard_eligible and can_shard) else 1
    table_meta[tbl] = {
        "parts": parts,
        "remaining": parts,
        "t0": None,
    }
    for part in range(1, parts + 1):
        tasks.append((tbl, part, parts))

lock = threading.Lock()


def run_task(task: tuple[str, int, int]) -> None:
    tbl, part, parts = task
    with lock:
        if table_meta[tbl]["t0"] is None:
            table_meta[tbl]["t0"] = time.monotonic()

    gen_cmd = [
        "tpcgen-cli",
        "tpch",
        "csv",
        "-s", sf,
        "-T", tbl,
        "-n", str(tpcgen_threads),
        "--quiet",
        "--no-progress",
        "--stdout",
    ]
    if parts > 1:
        gen_cmd.extend(["--parts", str(parts), "--part", str(part)])

    base_psql = [
        "psql",
        "-X",
        "-v", "ON_ERROR_STOP=1",
        "-h", pg_host,
        "-p", pg_port,
        "-U", pg_user,
        "-d", db_name,
    ]
    if parts == 1:
        psql_cmd = [
            *base_psql,
            "-1",
            "-c", "SET synchronous_commit = off;",
            "-c", f"TRUNCATE {tbl};",
            "-c", f"\\copy {tbl} FROM STDIN WITH (FORMAT csv, HEADER true, FREEZE true)",
        ]
    else:
        psql_cmd = [
            *base_psql,
            "-c", "SET synchronous_commit = off;",
            "-c", f"\\copy {tbl} FROM STDIN WITH (FORMAT csv, HEADER true)",
        ]

    gen = subprocess.Popen(gen_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert gen.stdout is not None and gen.stderr is not None
    psql = subprocess.Popen(psql_cmd, stdin=gen.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Allow gen to receive SIGPIPE if psql exits early.
    gen.stdout.close()

    psql_out, psql_err = psql.communicate()
    gen_err = gen.stderr.read()
    gen.stderr.close()
    gen_rc = gen.wait()

    if gen_rc != 0 or psql.returncode != 0:
        g_msg = gen_err.decode("utf-8", errors="replace").strip()
        p_msg = psql_err.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Stream load failed for {tbl} (part {part}/{parts}): "
            f"tpcgen-cli rc={gen_rc} ({g_msg}), psql rc={psql.returncode} ({p_msg})"
        )

    with lock:
        meta = table_meta[tbl]
        meta["remaining"] -= 1
        if meta["remaining"] == 0:
            dt = time.monotonic() - meta["t0"]
            print(f"[tpch] Loaded {tbl} ({meta['parts']} part(s)) in {dt:.1f}s", flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
    futures = [pool.submit(run_task, t) for t in tasks]
    for fut in concurrent.futures.as_completed(futures):
        fut.result()
PYEOF

"${PSQL_DB[@]}" -v sf="$SF" >/dev/null <<'SQL'
INSERT INTO _yaap_tpch_meta (id, sf)
VALUES (1, :'sf')
ON CONFLICT (id) DO UPDATE SET sf = EXCLUDED.sf, loaded_at = now();
SQL

if [[ "$SKIP_ANALYZE" -eq 0 ]]; then
  vac_jobs=$((JOBS > 8 ? 8 : JOBS))
  echo "[tpch] Running parallel VACUUM ANALYZE (jobs=${vac_jobs})..."
  vacuumdb -j "$vac_jobs" --analyze -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" "$DB_NAME" >/dev/null
fi

t_end=$(date +%s)
echo "[tpch] Row counts in '${DB_NAME}' (loaded in $((t_end - t_start))s):"
"${PSQL_DB[@]}" <<'SQL'
SET pg_yaap.enabled = off;
SELECT 'region' AS table_name, count(*) AS rows FROM region
UNION ALL SELECT 'nation', count(*) FROM nation
UNION ALL SELECT 'part', count(*) FROM part
UNION ALL SELECT 'supplier', count(*) FROM supplier
UNION ALL SELECT 'partsupp', count(*) FROM partsupp
UNION ALL SELECT 'customer', count(*) FROM customer
UNION ALL SELECT 'orders', count(*) FROM orders
UNION ALL SELECT 'lineitem', count(*) FROM lineitem;
SQL
