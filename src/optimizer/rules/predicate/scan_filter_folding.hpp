#pragma once

#include "optimizer/rules/optimizer_rule.hpp"

#include <memory>

namespace yaap {

class ScanFilterFolding : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	std::unique_ptr<LogicalOperator> Rewrite(std::unique_ptr<LogicalOperator> plan);
	std::unique_ptr<LogicalOperator> FoldIntoGet(std::unique_ptr<LogicalOperator> filter_plan);
};

}  // namespace yaap
