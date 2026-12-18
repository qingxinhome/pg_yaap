#pragma once

#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

class CommonSubplanElimination : public OptimizerRule {
public:
	explicit CommonSubplanElimination(size_t *shared_next_table_index = nullptr) noexcept
		: shared_next_table_index_(shared_next_table_index) {}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	size_t *shared_next_table_index_ = nullptr;
};

}  // namespace yaap
