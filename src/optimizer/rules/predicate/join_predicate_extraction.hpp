#pragma once

#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>
#include <set>

namespace yaap {

class Expression;

class JoinPredicateExtraction : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	std::unique_ptr<LogicalOperator> Rewrite(std::unique_ptr<LogicalOperator> plan);
	std::unique_ptr<LogicalOperator> ExtractFromFilter(
		std::unique_ptr<LogicalOperator> filter_plan);
	bool IsEquiJoinPredicate(Expression *expression,
							 const std::set<size_t> &left_tables,
							 const std::set<size_t> &right_tables);
};

}  // namespace yaap
