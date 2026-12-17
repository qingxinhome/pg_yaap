#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

/*
 * Uncorrelated Single-Table Scalar Aggregate Fusion (e.g. TPC-DS Q09):
 * Fuses K >= 2 uncorrelated scalar aggregate subqueries over the same base
 * relation R along a contiguous JOIN_SINGLE or CROSS_PRODUCT spine into a
 * single scan of R + a single ungrouped LogicalAggregate with per-aggregate
 * FILTER (WHERE ...) clauses.
 */
bool TryFuseUncorrelatedSingleTableScalarAggs(
	std::unique_ptr<LogicalOperator> &root,
	std::unique_ptr<LogicalOperator> &node,
	size_t &next_table_index,
	bool parent_is_positional = true);

class ScalarAggregateFusion : public OptimizerRule {
public:
	explicit ScalarAggregateFusion(size_t *shared_next_table_index = nullptr) noexcept
		: shared_next_table_index_(shared_next_table_index) {}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	size_t *shared_next_table_index_ = nullptr;
};

}  // namespace yaap
