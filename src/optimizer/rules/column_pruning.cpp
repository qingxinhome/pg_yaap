#include "optimizer/rules/column_pruning.hpp"

#include "optimizer/rewrite/column_pruning_rewriter.hpp"

#include <utility>

namespace yaap {

OptimizerPass
RemoveUnusedColumns::Pass() const
{
	return OptimizerPass::REMOVE_UNUSED_COLUMNS;
}

std::unique_ptr<LogicalOperator>
RemoveUnusedColumns::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	return PruneUnusedColumnsInPlan(std::move(plan), allow_unsafe_single_prune_);
}

}  // namespace yaap
