#include "optimizer/planner/logical_planner.hpp"

#include "optimizer/logical_operator.hpp"
#include "optimizer/planner/planner_normalizer.hpp"
#include "optimizer/stats_provider.hpp"

namespace yaap {

std::unique_ptr<LogicalOperator>
LogicalPlanner::Normalize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	PlannerNormalizer normalizer(stats_provider_);
	return normalizer.Normalize(std::move(plan));
}

}  // namespace yaap
