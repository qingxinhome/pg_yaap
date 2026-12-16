#pragma once

#include "optimizer/physical/physical_plan.hpp"

#include <vector>

namespace yaap {

void CanonicalizeAggregateRefs(
	PhysicalOperator &owner,
	std::vector<Expression *> &expressions,
	const std::vector<const PhysicalOperator *> &sources);

void CanonicalizePhysicalPlanAggregates(PhysicalOperator &op);

}  // namespace yaap
