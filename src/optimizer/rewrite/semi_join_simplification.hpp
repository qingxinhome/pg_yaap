#pragma once

#include <cstddef>
#include <memory>
#include <set>

namespace yaap {

class LogicalOperator;

/*
 * Shared Layer-2a SEMI/ANTI/MARK join IR rewrites:
 * - Strips redundant LIMIT / DISTINCT under SEMI/ANTI/MARK right children and
 *   folds statically empty non-throwing SEMI/ANTI right subtrees.
 * - Caps unused, uncorrelated, non-throwing duplicate-insensitive branches
 *   inside SEMI/ANTI/MARK right children with `LIMIT 1`.
 */
bool SimplifySemiAntiMarkJoinNode(std::unique_ptr<LogicalOperator> &plan);

void SimplifySemiAntiMarkJoinsInPlan(std::unique_ptr<LogicalOperator> &plan,
									 bool &changed);

void BoundSemiAntiMarkUnusedBranchesOnNode(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &extra_outer_tables,
	bool &changed);

void BoundAllSemiAntiMarkUnusedBranches(std::unique_ptr<LogicalOperator> &plan,
										bool &changed);

}  // namespace yaap
