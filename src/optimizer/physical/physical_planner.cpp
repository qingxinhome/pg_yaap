#include "optimizer/physical/physical_planner.hpp"

#include "optimizer/physical/access_path_selection.hpp"
#include "optimizer/physical/physical_plan_generator.hpp"

#include <utility>

namespace yaap {

std::unique_ptr<PhysicalOperator>
PhysicalPlanner::CreatePlan(
	std::unique_ptr<LogicalOperator> op,
	const AccessPathProvider *access_path_provider,
	const core::TypeRegistry *type_registry)
{
	if (!op) {
		return nullptr;
	}
	PhysicalPlanGenerator generator;
	auto plan = generator.Plan(std::move(op));
	if (plan != nullptr && access_path_provider != nullptr) {
		SelectPhysicalAccessPaths(plan, *access_path_provider, type_registry);
	}
	return plan;
}

void
PhysicalPlanner::SelectAccessPaths(
	std::unique_ptr<PhysicalOperator> &root,
	const AccessPathProvider &access_path_provider,
	const core::TypeRegistry *type_registry)
{
	if (root == nullptr) {
		return;
	}
	SelectPhysicalAccessPaths(root, access_path_provider, type_registry);
}

}  // namespace yaap
