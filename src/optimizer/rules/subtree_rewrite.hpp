#pragma once

#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <memory>
#include <utility>

namespace yaap {

inline void
EnsureProjectedColumn(LogicalGet &get, ProjectionIndex col_idx)
{
	for (const auto existing : get.projected_columns)
	{
		if (existing.index == col_idx.index)
			return;
	}
	get.projected_columns.push_back(col_idx);
}

/*
 * Traverses below any LogicalRecursiveCTE boundary before invoking `rewrite_fn`
 * on each non-recursive-CTE maximal subtree, threading a single monotonically
 * increasing `next_table_index` counter across sibling subtrees so newly
 * synthesized TableIndex IDs never collide across branches.
 */
template <typename Fn>
void
RewriteNonRecursiveCteSubtrees(std::unique_ptr<LogicalOperator> &node,
							   size_t &next_table_index,
							   Fn &&rewrite_fn)
{
	if (!node)
		return;
	if (SubtreeContainsRecursiveCte(node.get()))
	{
		for (auto &child : node->children)
			RewriteNonRecursiveCteSubtrees(child, next_table_index, rewrite_fn);
		return;
	}
	rewrite_fn(node, next_table_index);
}

/*
 * Executes a TableIndex-allocating subtree rewrite over `plan`. When
 * `shared_next_table_index` is non-null (e.g. passed by LogicalOptimizer),
 * reuses and advances the caller's pre-computed monotonic counter without
 * rescanning the tree via FindMaxTableIndex; otherwise computes it once locally.
 */
template <typename Fn>
std::unique_ptr<LogicalOperator>
RunTableAllocatingSubtreeRewrite(std::unique_ptr<LogicalOperator> plan,
								 size_t *shared_next_table_index,
								 Fn &&rewrite_fn)
{
	if (!plan)
		return nullptr;
	size_t local_next_table_index = 0;
	size_t &next_table_index = (shared_next_table_index != nullptr)
		? *shared_next_table_index
		: (local_next_table_index = FindMaxTableIndex(plan.get()) + 1);
	RewriteNonRecursiveCteSubtrees(plan, next_table_index, std::forward<Fn>(rewrite_fn));
	return plan;
}

}  // namespace yaap
