#pragma once

/*
 * operators/join/hash_join_runtime_filter.hpp
 *
 * Build-side Join Runtime Filter (min/max + partitioned atomic Bloom bitmap)
 * and build single-key range tracking helpers used by ExecHashJoin during
 * SinkChunk, Combine/FinishLocalSink, and Finalize.
 */

#include "operators/join/exec_hash_join.hpp"

namespace pg_yaap::pipeline::hash_join_detail {

void InitializeHashJoinRuntimeFilterStorage(ExecCtx &ctx, HashJoinRuntimeFilter *rf);

void UpdateHashJoinBuildFiltersForChunk(ExecCtx &ctx,
                                        HashJoinGlobalSinkState &global,
                                        HashJoinLocalSinkState &local,
                                        const PipelineChunk &in);

void PublishHashJoinLocalRuntimeFilters(HashJoinGlobalSinkState &global,
                                        HashJoinLocalSinkState &local);

void PublishHashJoinLocalKeyRange(HashJoinGlobalSinkState &global,
                                  HashJoinLocalSinkState &local);

void FinalizeAllHashJoinRuntimeFilters(HashJoinGlobalSinkState &global);

}  // namespace pg_yaap::pipeline::hash_join_detail
