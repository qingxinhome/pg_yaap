#pragma once

#include <memory>

namespace yaap {

class LogicalOperator;

enum class OptimizerPass {
	FILTER_PUSHDOWN,
	JOIN_PREDICATE_EXTRACTION,
	PREDICATE_PROPAGATION,
	SCAN_FILTER_FOLDING,
	REMOVE_UNUSED_COLUMNS,
	CARDINALITY_ESTIMATOR,
	JOIN_ORDER,
	EAGER_AGGREGATION,
	SCALAR_AGGREGATE_FUSION,
	CORRELATED_AGGREGATE_REUSE,
	SELF_JOIN_AGGREGATE_REWRITE,
	COMMON_SUBPLAN_ELIMINATION
};

class OptimizerRule {
public:
	virtual ~OptimizerRule() = default;
	virtual OptimizerPass Pass() const = 0;
	virtual std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) = 0;
};

}  // namespace yaap
