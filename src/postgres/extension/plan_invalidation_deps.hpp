#pragma once

#include <cstdint>
#include <vector>

#include "compiler/optimizer_plan_bundle.hpp"

namespace pg_yaap {

void AppendUniquePlanOid(std::vector<uint32_t> &dst, uint32_t oid);
void CollectOptimizerPlanDeps(const yaap::PhysicalOperator *root, OptimizerPlanBundle &bundle);

}  // namespace pg_yaap
