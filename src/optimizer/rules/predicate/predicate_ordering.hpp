#pragma once

#include "expression/expression.hpp"
#include "optimizer/logical_operator.hpp"

#include <cstdint>

namespace yaap {

uint32_t EstimateConjunctEvalCost(const Expression *expr);
void OrderFilterConjunctsInPlan(LogicalOperator *op);

}  // namespace yaap
