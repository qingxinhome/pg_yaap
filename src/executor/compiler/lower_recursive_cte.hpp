#pragma once

/*
 * compiler/lower_recursive_cte.hpp
 *
 * Physical plan inspection and branch lowering bridge for WITH RECURSIVE
 * queries. Compiles anchor, recursive-step, external materialized CTE, and
 * outer consumer branches while delegating fixpoint iteration, deduplication,
 * and multi-epoch spool lifecycle to runtime/recursive/.
 */

extern "C" {
#include "postgres.h"
#include "executor/executor.h"
}

#include "common/query_state.hpp"
#include "postgres/binding/optimizer_plan_bundle.hpp"

namespace pg_yaap {

bool PlanContainsRecursiveCte(const OptimizerPlanBundle &bundle);

bool ExecuteRecursiveOptimizerPlan(QueryDesc *queryDesc,
                                   PgYaapQueryState *state,
                                   const OptimizerPlanBundle &bundle,
                                   const char **failure_reason);

}  // namespace pg_yaap
