#pragma once

#include "optimizer/physical/physical_plan.hpp"

namespace yaap {

/*
 * Validates physical plan structural invariants:
 *  - ValidatePhysicalPlan: rejects unlowered / un-decorrelated query shapes
 *    (surviving BOUND_SUBQUERY, OPAQUE, sublink BOUND_PARAM, unresolved window
 *    or __deferred_* functions, uncanonicalized BoundAggregateExpression
 *    outside PhysicalHashAggregate::expressions, or un-decorrelated dependent
 *    PhysicalHashJoin) with UnsupportedQueryException before normalization.
 *  - ValidatePhysicalPlanBindings: post-normalization walk verifying every
 *    BoundColumnRefExpression resolves against its operator's available input
 *    or pre-projection ColumnBindings, throwing InternalPlanInvariantException
 *    on internal plan-binding bugs.
 */
void ValidatePhysicalPlan(const PhysicalOperator &root);
void ValidatePhysicalPlanBindings(const PhysicalOperator &root);

}  // namespace yaap
