#pragma once

/*
 * runtime/recursive/recursive_executor.hpp
 *
 * Top-level runtime session driver for multi-epoch recursive CTE queries.
 * Manages PipelineEpochRunner lifetime and RAII RecursiveSpoolTracker cleanup
 * while delegating plan-tree traversal and branch lowering to caller callbacks.
 */

extern "C" {
#include "postgres.h"
#include "executor/executor.h"
}

#include <functional>

#include "common/query_state.hpp"
#include "runtime/recursive/recursive_iteration.hpp"

namespace pg_yaap::pipeline::recursive {

using RecursiveSessionCallback = std::function<bool(PipelineEpochRunner &runner,
                                                    RecursiveSpoolTracker &tracker)>;

bool RunRecursiveExecutionSession(QueryDesc *queryDesc,
                                  PgYaapQueryState *state,
                                  const RecursiveSpoolOps &spool_ops,
                                  const RecursiveSessionCallback &session_cb,
                                  const char **failure_reason);

}  // namespace pg_yaap::pipeline::recursive
