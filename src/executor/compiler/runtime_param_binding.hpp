#pragma once

/*
 * compiler/runtime_param_binding.hpp
 *
 * Host parameter ($1, $2, ...) and SQLValueFunction (CURRENT_DATE,
 * CURRENT_USER, ...) plan-time slot collection, runtime evaluation, and DSA
 * parameter-table publication.
 */

extern "C" {
#include "postgres.h"
#include "executor/executor.h"
}

#include <cstdint>
#include <vector>

#include "common/query_state.hpp"
#include "expression/expr_compiler.hpp"
#include "optimizer/physical/physical_plan.hpp"

namespace pg_yaap::compiler_detail {

struct RuntimeParamCollector {
	std::vector<yaap::core::RuntimeParamSpec> specs;

	bool Bind(const yaap::Expression &expr,
	          uint32_t &out_slot_idx,
	          yaap::core::LogicalType &out_type);
};

void CollectParamsFromPlan(const yaap::PhysicalOperator *op,
                           RuntimeParamCollector &collector);

bool PlanRequiresRuntimeCompile(const yaap::PhysicalOperator *op);

bool EvalOptimizerRuntimeExpr(QueryDesc *queryDesc,
                              const yaap::core::TypeRegistry &reg,
                              const yaap::Expression &expr,
                              yaap::core::Value &out_val);

bool BindAndPublishRuntimeParams(QueryDesc *queryDesc,
                                 PgYaapQueryState *state,
                                 const yaap::core::TypeRegistry &reg,
                                 const std::vector<yaap::core::RuntimeParamSpec> &specs);

}  // namespace pg_yaap::compiler_detail
