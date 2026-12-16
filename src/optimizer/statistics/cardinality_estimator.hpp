#pragma once

#include "optimizer/optimizer_rule.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <cstddef>
#include <map>
#include <memory>

namespace yaap {

/*
 * Single-pass bottom-up cardinality and RelationStats estimator (O(N) in plan
 * size, eliminating O(depth^2) repeated subtree re-extractions).
 */
class CardinalityEstimator : public OptimizerRule {
public:
	explicit CardinalityEstimator(const StatsProvider *provider = nullptr) noexcept
		: statistics_helper_(provider) {}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	RelationStats Rewrite(LogicalOperator &plan);

	RelationStatisticsHelper statistics_helper_;
	std::map<size_t, size_t> cte_cardinalities_;
};

}  // namespace yaap
