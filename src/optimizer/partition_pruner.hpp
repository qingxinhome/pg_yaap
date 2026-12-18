#pragma once

#include "optimizer/logical_operator.hpp"

#include <vector>

namespace yaap {

/*
 * Host catalog hook for compile-time static partition pruning on LogicalGet
 * (Layer 0 -> Layer 3a). Runs inside LogicalOptimizer after ScanFilterFolding
 * so CardinalityEstimator and JoinOrderOptimizer observe pruned partition
 * cardinalities rather than whole-table cardinalities.
 */
class PartitionPruner {
public:
	virtual ~PartitionPruner() = default;

	virtual std::vector<PartitionLeafSpec> PruneLogicalGet(const LogicalGet &get) const = 0;
};

}  // namespace yaap
