#pragma once

#include "optimizer/logical_operator.hpp"

#include <memory>

namespace yaap {

/*
 * Two-phase whole-plan unused column pruning & dead projection compaction:
 * 1. Top-down required-binding pushdown across LogicalGet, LogicalValues,
 *    LogicalProjection, LogicalAggregate, LogicalWindow, and joins.
 * 2. Dead non-positional LogicalProjection column compaction + global binding remap.
 */
std::unique_ptr<LogicalOperator> PruneUnusedColumnsInPlan(
	std::unique_ptr<LogicalOperator> plan,
	bool allow_unsafe_single_prune = false);

}  // namespace yaap
