#pragma once

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/logical_operator.hpp"

#include <map>

namespace yaap {

using ProjectionConstantMap = std::map<BindingKey, const BoundConstantExpression *>;

/*
 * Bottom-up non-nullable constant propagation across projections, filters,
 * joins, window specs, sort keys (preserving one column ref under LIMIT WITH TIES),
 * and limit bounds.
 */
ProjectionConstantMap PropagateNonNullableProjectionConstants(
	LogicalOperator *op,
	bool &changed,
	bool under_limit_with_ties = false);

}  // namespace yaap
