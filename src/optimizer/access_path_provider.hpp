#pragma once

#include "optimizer/access_path.hpp"

namespace yaap {

/*
 * Host-neutral physical table access-path selection interface.
 * Decouples index / bitmap scan selection in PhysicalPlanner from logical
 * cardinality and selectivity estimation (StatsProvider).
 */
class AccessPathProvider {
public:
	virtual ~AccessPathProvider() = default;

	virtual bool SelectTableAccessPath(
		const TableAccessPathRequest &request,
		TableAccessPath &out_path) const
	{
		(void) request;
		(void) out_path;
		return false;
	}
};

}  // namespace yaap
