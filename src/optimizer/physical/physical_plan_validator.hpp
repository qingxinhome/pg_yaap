#pragma once

#include "optimizer/physical/physical_plan.hpp"

namespace yaap {

/*
 * Validates physical plan structural invariants after aggregate
 * canonicalization (ensuring no uncanonicalized BoundAggregateExpression
 * remains outside PhysicalHashAggregate::expressions).
 */
void ValidatePhysicalPlan(const PhysicalOperator &root);

}  // namespace yaap
