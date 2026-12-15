#pragma once

#include "expression/expression.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

class LogicalOperator;

void CollectReferencedTables(Expression* expression, std::set<size_t>& table_indexes);
void CollectOutputTables(LogicalOperator* op, std::set<size_t>& table_indexes);
bool IsSubset(const std::set<size_t>& candidate, const std::set<size_t>& container);
void AppendUniqueFilter(std::vector<std::unique_ptr<Expression>>& filters, std::unique_ptr<Expression> expression);
void RemapExpressionBindings(Expression* expression,
                             const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements);
void RemapPlanColumnBindings(LogicalOperator* op,
                             const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements);

} // namespace yaap
