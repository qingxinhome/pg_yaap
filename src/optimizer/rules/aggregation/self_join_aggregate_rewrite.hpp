#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

/*
 * Self-Join Filtered-Aggregate Reuse via Eager Aggregation (e.g. TPC-H Q18):
 * Hoists `[Filter(P)] -> InnerAgg(group=[R.k])` inside a SemiJoin branch into
 * a shared LogicalMaterializedCTE when an outer InnerJoin re-scans the same
 * base relation R and aggregates SUM / MIN / MAX(R.x) by transitive key R.k.
 */
bool TryRewriteSelfJoinFilteredAgg(std::unique_ptr<LogicalOperator> &node,
								   size_t &next_table_index);

class SelfJoinAggregateRewrite : public OptimizerRule {
public:
	explicit SelfJoinAggregateRewrite(size_t *shared_next_table_index = nullptr) noexcept
		: shared_next_table_index_(shared_next_table_index) {}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	size_t *shared_next_table_index_ = nullptr;
};

}  // namespace yaap
