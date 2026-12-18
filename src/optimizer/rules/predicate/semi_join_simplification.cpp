#include "optimizer/rules/predicate/semi_join_simplification.hpp"

#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/semi_join_simplification.hpp"

namespace yaap {

OptimizerPass
SemiJoinSimplification::Pass() const
{
	return OptimizerPass::SEMI_JOIN_SIMPLIFICATION;
}

std::unique_ptr<LogicalOperator>
SemiJoinSimplification::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	bool changed = false;
	SimplifySemiAntiMarkJoinsInPlan(plan, changed);
	BoundAllSemiAntiMarkUnusedBranches(plan, changed);
	return plan;
}

}  // namespace yaap
