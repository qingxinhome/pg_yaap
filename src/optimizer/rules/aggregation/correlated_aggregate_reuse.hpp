#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

/*
 * Correlated Scale-Invariant Delim-Aggregate Reuse (e.g. TPC-H Q17):
 * Hoists `left = [Proj] -> InnerJoin(T_outer, S)` into a LogicalMaterializedCTE
 * when the correlated RHS computes scale-invariant aggregates (AVG / MIN / MAX)
 * over an identical scan of T_inner grouped by the join key, eliminating the
 * duplicate full table scan and lowering the DelimJoin into a plain HashJoin.
 */
bool TryRewriteDelimScaleInvariantAgg(std::unique_ptr<LogicalOperator> &root,
									  std::unique_ptr<LogicalOperator> &node,
									  size_t &next_table_index);

class CorrelatedAggregateReuse : public OptimizerRule {
public:
	explicit CorrelatedAggregateReuse(size_t *shared_next_table_index = nullptr) noexcept
		: shared_next_table_index_(shared_next_table_index) {}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	size_t *shared_next_table_index_ = nullptr;
};

}  // namespace yaap
