# Configuration Reference

All `pg_yaap` runtime GUCs are registered in [`src/postgres/extension/guc.c`](../src/postgres/extension/guc.c) (invoked from `_PG_init()` in `src/postgres/extension/pg_yaap.c`).

## Complete GUC Reference

| Name | Type | Default | Range / Constraint | Unit | Context | Description |
|---|---|---|---|---|---|---|
| `pg_yaap.enabled` | `bool` | `on` | `on` / `off` | — | `PGC_USERSET` | Controls YAAP planning, `EXPLAIN`, and cached-plan invalidation for new query executions (toggling invalidates cached prepared plans; already-open cursor portals finish on the plan bound when opened). |
| `pg_yaap.routing_mode` | `enum` | `auto` | `auto` / `force` (`all`) | — | `PGC_USERSET` | QueryTree admission policy: `auto` routes zero-user-table, pure catalog (`relid < 16384`), PG-only (`FOR UPDATE`, RLS, SRF), selective indexed 1..4-table OLTP lookups, and single-table non-OLAP queries (no `ORDER BY`, or `ORDER BY` with integer constant/param `LIMIT + OFFSET <= 1000` and without `WITH TIES`) to PostgreSQL; `force` routes all supported `SELECT` queries to YAAP. |
| `pg_yaap.auto_routing_min_pages` | `int` | `0` | `0`–`INT_MAX` | pages | `PGC_USERSET` | Optional physical table-size gate for `routing_mode = 'auto'`: when `> 0`, queries whose referenced non-partitioned user relations total fewer heap pages than this threshold stay on PostgreSQL (`0` disables size gating). |
| `pg_yaap.numeric_mode` | `enum` | `strict` | `strict` / `bounded` | — | `PGC_USERSET` | `NUMERIC` compatibility policy: `strict` (default) falls back to PostgreSQL at plan time whenever exact arbitrary-precision semantics cannot be proven (unconstrained `NUMERIC` columns/parameters/casts/host returns, fixed-scale `DECIMAL` division or `AVG`/`STDDEV`/`VAR_*` aggregates/windows, or `+`/`-`/`*` whose result scale exceeds 18 or precision exceeds 38), forbids silent `numeric_round`, and invalidates cached prepared plans on mode transitions; `bounded` enables fixed-point 64/128-bit `DECIMAL` acceleration across all `NUMERIC` queries. |
| `pg_yaap.parallel_max_workers` | `int` | `4` | `0`–`1024` | workers | `PGC_USERSET` | Maximum PostgreSQL parallel workers requested per query. |
| `pg_yaap.leader_participation` | `bool` | `off` | `on` / `off` | — | `PGC_USERSET` | Allows the leader backend to execute pipeline tasks alongside (or instead of) background workers. |
| `pg_yaap.jit` | `enum` | `auto` | `auto` (`on`) / `off` / `required` | — | `PGC_USERSET` | Controls optional LLVM JIT heap tuple deformation into `DataChunk` columns. |
| `pg_yaap.jit_provider` | `string` | `yaap_llvmjit` | Shared library name or path | — | `PGC_SUSET` | Shared library name or path for the optional LLVM JIT provider. |
| `pg_yaap.hash_join_partition_probe` | `bool` | `on` | `on` / `off` | — | `PGC_USERSET` | Uses radix-partitioned Hybrid Hash Join when running with multiple workers; `off` uses the non-hybrid probe path. |
| `pg_yaap.memory_limit` | `int` | `256` (`256MB`) | `64`–`INT_MAX / 1024` | MB | `PGC_USERSET` | Hard shared budget for operator breaker payloads in DSA (not whole-query RSS). |
| `pg_yaap.memory_soft_limit` | `int` | `-1` | `-1`–`INT_MAX / 1024` | MB | `PGC_USERSET` | Soft threshold that triggers operator spilling; `-1` uses 75% of `pg_yaap.memory_limit`. |
| `pg_yaap.dsa_memory_limit` | `int` | `-1` | `-1` or `>= memory_limit` | MB | `PGC_USERSET` | Ceiling on active PostgreSQL DSA segment capacity; `-1` uses `payload + min(payload / 2, 4 GiB) - external_control`. |
| `pg_yaap.global_memory_limit` | `int` | `0` | `0` or `64`–`INT_MAX / 1024` | MB | `PGC_SUSET` | Instance-wide shared breaker memory ceiling enforced atomically across all concurrent YAAP queries via PostgreSQL DSM Registry (`0` disables instance-wide capping). |
| `pg_yaap.trace_mode` | `enum` | `off` | `off` / `basic` / `detail` | — | `PGC_USERSET` | Cross-platform Execution Trace & Profiling mode: `off` disables tracing, `basic` records task/pipeline wall + thread CPU time and process `getrusage`, `detail` additionally records coarse-grained spill/eviction/lock/backpressure wait events. |
| `pg_yaap.trace_buffer_mb` | `int` | `1` (`1MB`) | `1`–`16` | MB | `PGC_USERSET` | Per-process trace ring capacity (leader and each worker; allocated from `pg_yaap.dsa_memory_limit` separately from `pg_yaap.memory_limit`, capped at 64 MB and `<= 50%` of `dsa_limit`). |
| `pg_yaap.trace_output_dir` | `string` | `""` | Absolute server path, no `..`, `< MAXPGPATH - 96` | — | `PGC_SUSET` | Server-side directory for exported Perfetto Chrome Trace JSON files (requires superuser or `pg_write_server_files`). |
| `pg_yaap.trace_hooks` | `bool` | `off` | `on` / `off` | — | `PGC_USERSET` | Emits `LOG`-level diagnostic traces on hook entry, admission, and plan lowering. |
| `pg_yaap.trace_execution_path` | `bool` | `off` | `on` / `off` | — | `PGC_USERSET` | Emits one low-noise `LOG` line per executed query summarizing dispatch path. |

## Memory & Server Settings Interaction

- **`pg_yaap.memory_limit` vs. `pg_yaap.dsa_memory_limit` vs. `pg_yaap.global_memory_limit` vs. RSS:** `pg_yaap.memory_limit` caps per-query shared pipeline-breaker payloads (`> 1 GiB` single allocations automatically use PG's `DSA_ALLOC_HUGE`); `pg_yaap.dsa_memory_limit` caps per-query active DSA segment capacity; `pg_yaap.global_memory_limit` (when `> 0`) caps aggregate shared breaker memory across all concurrent YAAP queries in the PostgreSQL instance and triggers soft-limit operator spilling at 75% of the global ceiling. Worker-private `MemoryContext`s, LLVM JIT state (bounded by the 8 MiB shared `.o` cache ring and 64-entry L1 cache), `shared_buffers`, and OS caches are outside these breaker budgets.
- **Worker limits:** YAAP parallel workers share `max_parallel_workers` with PostgreSQL parallel queries and consume the common `max_worker_processes` slots. `pg_yaap.parallel_max_workers` is a per-query request, not a guarantee: when slots are unavailable, a query runs with fewer workers or on the leader.
- **`shared_buffers` & `io_method`:** Heap scans consume PostgreSQL's native Buffer Manager and `ReadStream` API and honor standard PG I/O GUCs (`io_method`, `effective_io_concurrency`, `io_combine_limit`, `io_max_concurrency`).
