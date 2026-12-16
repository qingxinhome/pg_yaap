#pragma once

#include "optimizer/rules/optimizer_rule.hpp"
#include "optimizer/stats_provider.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

class EagerAggregation : public OptimizerRule {
public:
	explicit EagerAggregation(const StatsProvider *stats_provider = nullptr,
							  size_t *shared_next_table_index = nullptr) noexcept
		: stats_provider_(stats_provider),
		  shared_next_table_index_(shared_next_table_index) {}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	const StatsProvider *stats_provider_ = nullptr;
	size_t *shared_next_table_index_ = nullptr;
};

}  // namespace yaap
