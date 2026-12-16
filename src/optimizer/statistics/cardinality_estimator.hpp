#pragma once

#include "optimizer/statistics/relation_statistics.hpp"

#include <cstddef>
#include <map>
#include <memory>

namespace yaap {

/*
 * Single-pass bottom-up cardinality and RelationStats estimator (O(N) in plan
 * size, eliminating O(depth^2) repeated subtree re-extractions).
 *
 * Pure Layer-2b statistics service shared by both PlannerNormalizer (Layer 3b)
 * and LogicalOptimizer (Layer 3a) without inheriting Layer-3a OptimizerRule.
 */
class CardinalityEstimator {
public:
	explicit CardinalityEstimator(const StatsProvider *provider = nullptr) noexcept
		: statistics_helper_(provider) {}

	void Estimate(LogicalOperator &plan);
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan);

private:
	RelationStats Rewrite(LogicalOperator &plan);

	RelationStatisticsHelper statistics_helper_;
	std::map<size_t, size_t> cte_cardinalities_;
};

}  // namespace yaap
