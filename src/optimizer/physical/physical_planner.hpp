#pragma once

#include "optimizer/access_path_provider.hpp"
#include "optimizer/physical/physical_plan.hpp"

#include <memory>

namespace yaap {

class LogicalOperator;

class PhysicalPlanner {
public:
	std::unique_ptr<PhysicalOperator> CreatePlan(
		std::unique_ptr<LogicalOperator> op,
		const AccessPathProvider *access_path_provider = nullptr,
		const core::TypeRegistry *type_registry = nullptr);

	void SelectAccessPaths(
		std::unique_ptr<PhysicalOperator> &root,
		const AccessPathProvider &access_path_provider,
		const core::TypeRegistry *type_registry = nullptr);
};

}  // namespace yaap
