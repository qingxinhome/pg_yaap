#pragma once

#include "optimizer/analysis/binding_analysis.hpp"

#include <map>
#include <memory>
#include <vector>

namespace yaap {

void AppendUniqueFilter(std::vector<std::unique_ptr<Expression>> &filters,
						std::unique_ptr<Expression> expression);

void RemapExpressionBindings(Expression *expression,
							 const std::map<BindingKey, ColumnBinding> &replacements);

void RemapPlanColumnBindings(LogicalOperator *op,
							 const std::map<BindingKey, ColumnBinding> &replacements,
							 const LogicalOperator *skip_subtree = nullptr,
							 const LogicalOperator *skip_cte_output_bindings = nullptr);

}  // namespace yaap
