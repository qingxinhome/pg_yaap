#pragma once

/*
 * operators/join/hash_join_repartition.hpp
 *
 * Recursive sub-partitioning (DFS depth <= kMaxRepartitionDepth) and bounded
 * unbreakable-skew build chunking for Hybrid Hash Join.
 */

#include "operators/join/hash_join_batch_manager.hpp"

namespace pg_yaap::pipeline::hash_join_hybrid {

void RetireSegmentChain(ExecCtx &ctx, dsa_pointer arena_dp, dsa_pointer first_dp);

void RetireSubPartitionBuild(ExecCtx &ctx,
                             HashJoinSharedPayload *build,
                             dsa_pointer key_first_dp,
                             dsa_pointer row_first_dp);

BatchPlan DescribeSubPartitionBatch(ExecCtx &ctx,
                                    ExecHashJoin &join,
                                    HashJoinSharedPayload *build,
                                    const SubPartitionItem &item);

dsa_pointer CreateSubPartitionBatch(ExecCtx &ctx,
                                    ExecHashJoin &join,
                                    HashJoinSharedPayload *build,
                                    ProbePayload *p,
                                    const SubPartitionItem &item);

void ReleaseActiveSkewWindow(ExecCtx &ctx,
                             HashJoinSharedPayload *build,
                             ProbePayload *p,
                             bool retire_remaining);

void StartSkewedSubPartitionChunks(ExecCtx &ctx,
                                   ExecHashJoin &join,
                                   HashJoinSharedPayload *build,
                                   ProbePayload *p,
                                   const SubPartitionItem &item,
                                   uint64_t hard_avail);

dsa_pointer CreateSkewChunkBatch(ExecCtx &ctx,
                                 ExecHashJoin &join,
                                 HashJoinSharedPayload *build,
                                 ProbePayload *p);

void RepartitionAndPushSubItems(ExecCtx &ctx,
                                ExecHashJoin &join,
                                HashJoinSharedPayload *build,
                                ProbePayload *p,
                                uint32_t root_part,
                                uint32_t new_depth,
                                bool from_top_level,
                                const SubPartitionItem *parent_item);

}  // namespace pg_yaap::pipeline::hash_join_hybrid
