#pragma once

#include "optimizer/rules/optimizer_rule.hpp"

#include <memory>

namespace yaap {

class RemoveUnusedColumns : public OptimizerRule {
public:
	explicit RemoveUnusedColumns(bool allow_unsafe_single_prune = false) noexcept
		: allow_unsafe_single_prune_(allow_unsafe_single_prune)
	{
	}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	bool allow_unsafe_single_prune_ = false;
};

}  // namespace yaap
