#pragma once

#include <memory>

#include "core/expression/expression.hpp"
#include "optimizer/logical_operator.hpp"

namespace yaap {

/*
 * Algebraic constant-NULL, three-valued boolean, CASE/COALESCE, and strict-NULL
 * expression folding shared between pre-decorrelation normalization
 * (PlannerNormalizer) and post-decorrelation FilterPushdown.
 *
 * When `in_filter_truth_context` is true (top-level filter predicates, CASE
 * WHEN conditions, and plain INNER JOIN quals where UNKNOWN and FALSE both
 * reject the tuple), top-level and AND/OR-nested constant NULL arms normalize
 * to FALSE, matching PostgreSQL's canonicalize_qual / eval_const_expressions.
 */
void FoldConstantNullExpr(std::unique_ptr<Expression>& expr,
                          bool in_filter_truth_context = false);

void FoldConstantNullExpressionsInPlan(LogicalOperator* op);

} // namespace yaap
