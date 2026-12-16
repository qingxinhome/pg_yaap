#pragma once

#include "optimizer/statistics/relation_statistics.hpp"

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace yaap {
namespace stats_detail {

size_t ClampCardinality(double value, size_t upper_bound);
size_t MergeMinDelimCard(size_t a, size_t b) noexcept;
void CapDelimGetCardinality(LogicalOperator *plan, size_t upper_bound) noexcept;
void CapColumnDistinctCounts(RelationStats &stats);
void AppendUniqueKeyDedup(std::vector<UniqueKeyInfo> &target, UniqueKeyInfo uk);
void RemapUniqueKeys(const RelationStats &src_stats,
					 const std::map<ColumnBindingKey, ColumnBindingKey> &src_to_dst,
					 size_t min_domain_card,
					 std::vector<UniqueKeyInfo> &out_keys);
void FlattenAndConditions(Expression *expr, std::vector<Expression *> &out);
bool IsComparisonOperator(const std::string &op_name) noexcept;
bool IsEqualityConditionExpr(const Expression *expression) noexcept;

}  // namespace stats_detail
}  // namespace yaap
