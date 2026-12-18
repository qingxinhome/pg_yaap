#pragma once

#include "optimizer/logical_operator.hpp"

namespace yaap {

void ForceSubtreeScansEmpty(LogicalOperator *op,
							bool preserve_limit_barrier = false,
							bool clear_onetime_gates = false,
							bool from_runtime_contradiction = false);
void ForceSubtreeScansEmptyIfSafe(LogicalOperator *op,
								  bool from_runtime_contradiction = false);
void PropagateEmptySubtreesIfSafe(LogicalOperator *op);

}  // namespace yaap
