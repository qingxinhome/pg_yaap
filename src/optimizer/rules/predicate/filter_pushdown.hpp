#pragma once

#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>
#include <set>
#include <vector>

namespace yaap {

class Expression;

class FilterPushdown : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	std::unique_ptr<LogicalOperator> Rewrite(std::unique_ptr<LogicalOperator> plan);
	std::unique_ptr<LogicalOperator> PushIntoCrossProduct(
		std::unique_ptr<LogicalOperator> filter_plan);
	std::unique_ptr<LogicalOperator> PushIntoProjection(
		std::unique_ptr<LogicalOperator> filter_plan);
	std::unique_ptr<LogicalOperator> PushIntoAggregate(
		std::unique_ptr<LogicalOperator> filter_plan);
	std::unique_ptr<LogicalOperator> PushIntoSetOperation(
		std::unique_ptr<LogicalOperator> filter_plan);
	void CheckMarkToSemi(LogicalOperator *plan, std::set<size_t> table_bindings);
	void SplitConjunctions(std::vector<std::unique_ptr<Expression>> &expressions);
};

}  // namespace yaap
