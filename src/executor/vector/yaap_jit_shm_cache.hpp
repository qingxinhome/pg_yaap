#pragma once

#include "vector/yaap_jit_provider.h"

#include <cstdint>

namespace pg_yaap {

struct YaapJitShmCacheStats {
	uint64_t hits = 0;
	uint64_t misses = 0;
	uint64_t stores = 0;
	uint64_t single_flight_waits = 0;
	uint64_t ring_bytes_written = 0;
};

/*
 * Pre-attaches the PostgreSQL 18 DSM-Registry PIC .o shared cache segment
 * outside provider C++ mutex frames when no LWLocks are held.
 */
void pg_yaap_jit_shm_cache_preattach() noexcept;

/*
 * Returns process-ready PIC .o cache callbacks backed by a PostgreSQL 18
 * DSM-Registry shared memory segment (works both under shared_preload_libraries
 * and dynamic LOAD 'pg_yaap' across sessions and parallel bgworkers).
 */
const YaapJitObjCacheCallbacks *pg_yaap_jit_shm_cache_callbacks() noexcept;

/*
 * Releases any in-flight compilation claims held by the current backend
 * (safe to invoke at query boundaries, PG_CATCH, and before_shmem_exit).
 */
void pg_yaap_jit_shm_cache_abort_owned_claims() noexcept;

/* Reads current cluster-wide SHM .o cache counters (returns false if unattached). */
bool pg_yaap_jit_shm_cache_get_stats(YaapJitShmCacheStats *out_stats) noexcept;

}  // namespace pg_yaap
