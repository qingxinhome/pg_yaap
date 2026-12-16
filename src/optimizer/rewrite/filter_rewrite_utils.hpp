#pragma once

#include "optimizer/analysis/binding_analysis.hpp"

#include <map>
#include <memory>
#include <vector>

namespace yaap {

class Expression;
class LogicalOperator;
class LogicalWindow;

void SplitConjunctionList(std::vector<std::unique_ptr<Expression>> &expressions);

std::unique_ptr<LogicalOperator> MakeFilterNode(
	std::unique_ptr<LogicalOperator> child,
	std::vector<std::unique_ptr<Expression>> expressions);

bool CanRewriteProjectionFilter(
	const Expression *expression,
	const std::map<BindingKey, Expression *> &replacements);

bool CanPushFilterThroughWindow(const Expression *expression, const LogicalWindow &window);

}  // namespace yaap
