#pragma once

#include "optimizer/access_path_provider.hpp"
#include "optimizer/physical/physical_plan.hpp"

#include <memory>

namespace yaap {

/*
 * Selects physical table access paths (SeqScan, IndexScan, IndexOnlyScan,
 * BitmapHeapScan) and elides PhysicalOrderBy nodes satisfied by index order.
 * Depends only on AccessPathProvider rather than StatsProvider.
 */
void SelectPhysicalAccessPaths(
	std::unique_ptr<PhysicalOperator> &root,
	const AccessPathProvider &access_path_provider,
	const core::TypeRegistry *type_registry = nullptr);

}  // namespace yaap
