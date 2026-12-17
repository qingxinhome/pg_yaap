#pragma once

/*
 * operators/aggregate/pre_aggregation_policy.hpp
 *
 * Adaptive local pre-aggregation policy (3-way Merging / Frozen L2 AHT / Pure
 * Bypass), bypass slab block allocation, and Top-N group-key prefix pruning
 * for ExecHashAggregate.
 */

#include <cstdint>

#include "operators/aggregate/exec_hash_aggregate_internal.hpp"

namespace pg_yaap::pipeline::hash_agg_detail {

void MaybeEnableLocalAhtBypass(ExecCtx &ctx,
                               HashAggLocalSinkState &local,
                               uint64_t min_probes);

void MaybePromoteFrozenLocalAhtToBypass(ExecCtx &ctx,
                                        HashAggLocalSinkState &local);

HashAggBypassBlock *AcquireBypassBlockForAppend(ExecCtx &ctx,
                                                HashAggGlobalSinkState &global,
                                                HashAggLocalSinkState &local,
                                                uint32_t part_idx);

void RecordCandidateHashAggTopNKey(const HashAggTopNFilterSpec &tf,
                                   HashAggGlobalSinkState &global,
                                   HashAggLocalSinkState &local,
                                   const PipelineChunk &in,
                                   uint16_t slot,
                                   uint16_t row_idx);

void RecordInsertedHashAggTopNKey(const HashAggTopNFilterSpec &tf,
                                  HashAggGlobalSinkState &global,
                                  HashAggLocalSinkState &local,
                                  const PipelineChunk &in,
                                  uint16_t slot,
                                  uint16_t row_idx);

uint16_t ScreenHashAggChunkByTopNBound(const HashAggTopNFilterSpec &tf,
                                       HashAggGlobalSinkState &global,
                                       HashAggLocalSinkState &local,
                                       PipelineChunk &in);

}  // namespace pg_yaap::pipeline::hash_agg_detail
