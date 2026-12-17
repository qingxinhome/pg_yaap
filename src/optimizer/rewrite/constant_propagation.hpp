#pragma once

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/logical_operator.hpp"

#include <map>

namespace yaap {

struct PropagatedConstant {
	const BoundConstantExpression *expr = nullptr;
	bool force_runtime_derived = false;
};

using ProjectionConstantMap = std::map<BindingKey, PropagatedConstant>;

/*
 * Bottom-up non-nullable constant propagation across projections, filters,
 * joins, window specs, sort keys (preserving one column ref under LIMIT WITH TIES),
 * and limit bounds. Constants crossing subquery pull-up barriers (DISTINCT,
 * WINDOW, LIMIT) are marked runtime-derived so downstream folding preserves
 * child evaluation side effects.
 */
ProjectionConstantMap PropagateNonNullableProjectionConstants(
	LogicalOperator *op,
	bool &changed,
	bool under_limit_with_ties = false);

}  // namespace yaap
