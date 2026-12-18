#pragma once

/*
 * compiler/topn_pipeline_opt.hpp
 *
 * Two-stage TopN optimization separated from generic physical operator lowering:
 *   1. Physical Plan Analysis & Profitability (CanPeelProjectionForLateTopN,
 *      ExprIsDeterministicForLateTopN, CollectExprColRefsForLateTopN,
 *      TryAnalyzeLateMaterializedTopN): inspects subtree shape, determinism,
 *      and deferred varlena/fixed column byte savings.
 *   2. Pipeline Graph Lowering & Dynamic Filtering
 *      (LowerLateMaterializedTopNPipeline, TryAttachSamePipelineTopNFilter,
 *      TryAttachHashAggTopNPrefixPruning): wires HeapFetch, shared TopN bound
 *      channels, and scan/hash-aggregate prefix filters onto DraftPipelines.
 */

#include <cstdint>
#include <vector>

#include "compiler/pipeline_compiler_internal.hpp"

namespace pg_yaap::compiler_detail {

struct LateTopNPlan {
	bool                      enabled = false;
	uint16_t                  rowref_slot = 0;
	std::vector<ColumnSchema> eager_schema;
	std::vector<ColumnSchema> topn_schema;
	std::vector<ColumnSchema> deferred_schema;
	std::vector<SortKeyDesc>  topn_sort_keys;
	bool                      has_pre_sort_proj = false;
	yaap::core::ExprProgram   pre_sort_prog;
};

/* Stage 1: Semantic legality & profitability analysis over PhysicalOperator. */
bool ExprIsDeterministicForLateTopN(const yaap::Expression *root);
void CollectExprColRefsForLateTopN(
    const yaap::Expression *root,
    std::vector<const yaap::BoundColumnRefExpression *> &refs);
bool CanPeelProjectionForLateTopN(const yaap::PhysicalProjection *opt_proj,
                                  bool has_runtime_param,
                                  bool has_limit,
                                  uint64_t limit_count,
                                  uint64_t keep_rows_u64);
bool TryAnalyzeLateMaterializedTopN(const yaap::PhysicalOrderBy &order,
                                    const yaap::PhysicalProjection *opt_proj,
                                    bool peel_opt_proj,
                                    const CompiledStream &child,
                                    const std::vector<SortKeyDesc> &sort_keys,
                                    LoweringContext &lctx,
                                    LateTopNPlan &plan);

/* Stage 2: Pipeline graph structure lowering & dynamic filter attachment. */
bool LowerLateMaterializedTopNPipeline(
    const yaap::PhysicalLimit &limit,
    const yaap::PhysicalProjection *opt_proj,
    bool peel_opt_proj,
    const LateTopNPlan &late_plan,
    const TupleDataLayoutSpec &payload_layout,
    yaap::core::RelOffset input_schema_off,
    yaap::core::RelOffset payload_layout_off,
    yaap::core::RelSlice<SortKeyDesc> sort_keys_slice,
    uint32_t keep_rows,
    uint64_t limit_offset,
    LoweringContext &lctx,
    CompiledStream &child,
    CompiledStream &out);

void TryAttachSamePipelineTopNFilter(const yaap::PhysicalOrderBy &order,
                                     const CompiledStream &child,
                                     const std::vector<SortKeyDesc> &sort_keys,
                                     const TupleDataLayoutSpec &payload_layout,
                                     uint32_t producer_pid,
                                     LoweringContext &lctx);

void TryAttachHashAggTopNPrefixPruning(const yaap::PhysicalOrderBy &order,
                                       const yaap::PhysicalLimit &limit,
                                       const CompiledStream &child,
                                       const std::vector<SortKeyDesc> &sort_keys,
                                       uint32_t keep_rows,
                                       uint32_t producer_pid,
                                       LoweringContext &lctx);

}  // namespace pg_yaap::compiler_detail
