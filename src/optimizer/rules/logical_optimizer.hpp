#pragma once

#include "optimizer/rules/optimizer_rule.hpp"
#include "optimizer/stats_provider.hpp"

#include <memory>

namespace yaap {

class LogicalOptimizer {
public:
	explicit LogicalOptimizer(const StatsProvider *stats_provider = nullptr) noexcept
		: stats_provider_(stats_provider) {}
	~LogicalOptimizer() = default;

	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan);

private:
	void RunOptimizer(OptimizerPass pass,
					  OptimizerRule &rule,
					  std::unique_ptr<LogicalOperator> &plan);
	const StatsProvider *stats_provider_ = nullptr;
};

using OptimizerCore = LogicalOptimizer;

}  // namespace yaap
