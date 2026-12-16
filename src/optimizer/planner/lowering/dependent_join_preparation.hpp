#pragma once

#include "optimizer/analysis/binding_analysis.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <set>

namespace yaap {

class LogicalOperator;

/*
 * Pre-decorrelation dependent-join normalization (strictly confined to
 * correlated LOGICAL_DEPENDENT_JOIN nodes):
 * - Simplifies SEMI/ANTI/MARK right children on dependent joins so decorrelation
 *   does not synthesize unnecessary window/distinct scaffolding.
 * - Hoists outer-only non-throwing filters and uncorrelated scalar JOIN_SINGLE
 *   subqueries out of dependent join right spines.
 * - Lifts outer-only pass-through projection columns and converts dependent
 *   joins with zero remaining outer references into standard comparison joins.
 */
void PrepareDependentJoinsForDecorrelation(std::unique_ptr<LogicalOperator> &plan,
										   const std::set<size_t> &ancestor_outer_tables,
										   std::map<BindingKey, ColumnBinding> &replacements,
										   bool &changed);

}  // namespace yaap
