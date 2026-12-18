#pragma once

#include "optimizer/physical/physical_plan.hpp"

namespace yaap {

/*
 * Validates physical plan structural invariants:
 *  - ValidatePhysicalPlan: ensures no uncanonicalized BoundAggregateExpression
 *    remains outside PhysicalHashAggregate::expressions.
 *  - ValidatePhysicalPlanBindings: post-normalization walk verifying every
 *    BoundColumnRefExpression resolves against its operator's available input
 *    or pre-projection ColumnBindings.
 */
void ValidatePhysicalPlan(const PhysicalOperator &root);
void ValidatePhysicalPlanBindings(const PhysicalOperator &root);

}  // namespace yaap
