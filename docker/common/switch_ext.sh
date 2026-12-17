#!/usr/bin/env bash
set -euo pipefail

# Switch active PostgreSQL extension bundle between upstream pg_duckdb and
# pg_mooncake (which requires its own bundled pg_duckdb fork + libduckdb.so).

PG_MAJOR="${PG_MAJOR:-18}"
PGLIB="/usr/lib/postgresql/${PG_MAJOR}/lib"
PGEXT="/usr/share/postgresql/${PG_MAJOR}/extension"
BUNDLES_DIR="/opt/pg_yaap/ext_bundles"
STATE_FILE="${BUNDLES_DIR}/.active"

usage() {
  cat <<'EOF'
Usage: pg_yaap_switch_ext <pg_duckdb|pg_mooncake|status>

Switch the active DuckDB-family PostgreSQL extension bundle without recompiling:
  pg_duckdb    Activate upstream pg_duckdb (aliases: duckdb, duckdb_123)
  pg_mooncake  Activate pg_mooncake + its bundled pg_duckdb fork (alias: mooncake)
  status       Show available bundles and which bundle is currently active

Note: Restart PostgreSQL after switching so shared_preload_libraries reloads the
new shared objects cleanly.
EOF
}

list_available() {
  local avail=()
  [[ -d "${BUNDLES_DIR}/pg_duckdb" ]] && avail+=("pg_duckdb")
  [[ -d "${BUNDLES_DIR}/pg_mooncake" ]] && avail+=("pg_mooncake")
  if [[ ${#avail[@]} -eq 0 ]]; then
    echo "none"
  else
    local IFS=", "
    echo "${avail[*]}"
  fi
}

detect_active() {
  if [[ -f "$STATE_FILE" ]]; then
    cat "$STATE_FILE"
    return 0
  fi
  if [[ -f "${PGLIB}/pg_mooncake.so" ]]; then
    echo "pg_mooncake"
  elif [[ -f "${PGLIB}/pg_duckdb.so" ]]; then
    echo "pg_duckdb"
  else
    echo "none"
  fi
}

activate_bundle() {
  local target="$1"
  local src="${BUNDLES_DIR}/${target}"
  if [[ ! -d "${src}/lib" || ! -d "${src}/extension" ]]; then
    echo "[pg_yaap_switch_ext] ERROR: Bundle '${target}' is not installed in ${BUNDLES_DIR}." >&2
    echo "[pg_yaap_switch_ext] Available bundles: $(list_available)" >&2
    exit 1
  fi
  if [[ ! -w "$PGLIB" || ! -w "$PGEXT" ]]; then
    echo "[pg_yaap_switch_ext] ERROR: Write permission required on ${PGLIB} and ${PGEXT} (run as root)." >&2
    exit 1
  fi

  rm -f "${PGLIB}/pg_duckdb.so" "${PGLIB}/libduckdb.so" "${PGLIB}/pg_mooncake.so"
  rm -f "${PGEXT}"/pg_duckdb* "${PGEXT}"/pg_mooncake*

  cp -a "${src}/lib/." "${PGLIB}/"
  cp -a "${src}/extension/." "${PGEXT}/"
  printf '%s\n' "$target" > "$STATE_FILE"
  echo "[pg_yaap_switch_ext] Active bundle: ${target}"
}

cmd="${1:-status}"
case "$cmd" in
  pg_duckdb|duckdb|duckdb_123)
    activate_bundle "pg_duckdb"
    ;;
  pg_mooncake|mooncake)
    activate_bundle "pg_mooncake"
    ;;
  status)
    echo "Active bundle:    $(detect_active)"
    echo "Available bundles: $(list_available)"
    ls -lh "${PGLIB}/pg_duckdb.so" "${PGLIB}/libduckdb.so" "${PGLIB}/pg_mooncake.so" 2>/dev/null || true
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    echo "[pg_yaap_switch_ext] Unknown command: ${cmd}" >&2
    usage >&2
    exit 2
    ;;
esac
