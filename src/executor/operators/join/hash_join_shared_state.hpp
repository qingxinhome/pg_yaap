#pragma once

/*
 * operators/join/hash_join_shared_state.hpp
 *
 * Operator-private DSA-resident mutable shared payloads for ExecHashJoin,
 * ExecHashJoinProbe, and ExecHashJoinSource.
 */

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <cstdint>

namespace pg_yaap::pipeline {

struct HashJoinLocalBuildRegistryEntry {
	dsa_pointer build_keys_dp;
	dsa_pointer build_rows_dp;
	dsa_pointer build_key_segment_desc_dp;
	dsa_pointer build_row_segment_desc_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	dsa_pointer partition_state_dp;
	uint32_t    row_count;
	uint32_t    key_heap_used;
	uint32_t    row_heap_used;
	uint32_t    global_row_offset;
	uint32_t    global_key_heap_offset;
	uint32_t    global_row_heap_offset;
};

struct HashJoinLocalPartitionState {
	dsa_pointer build_key_segment_desc_dp;
	dsa_pointer build_row_segment_desc_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	uint32_t    row_count;
	uint32_t    _pad;
};

struct HashJoinBatchRowRef {
	uint32_t segment_index;
	uint32_t row_offset;
};

struct HashJoinBatchSegment {
	dsa_pointer descriptor_dp;
	dsa_pointer payload_dp;
	uint32_t    arena_id;
	uint32_t    segment_id;
	uint32_t    generation;
	uint32_t    capacity;
};

struct HashJoinBatch {
	uint64_t         partition_mask;
	uint64_t         charged_bytes;
	uint32_t         row_count;
	uint32_t         hash_capacity;
	uint32_t         segment_count;
	uint32_t         segment_map_count;
	dsa_pointer      segments_dp;
	dsa_pointer      segment_map_dp;
	dsa_pointer      hash_table_dp;
	dsa_pointer      hash_links_dp;
	dsa_pointer      hash_salts_dp;
	dsa_pointer      key_refs_dp;
	dsa_pointer      row_refs_dp;
	uint32_t         partition_offsets[64];
	uint32_t         bucket_offsets[64];
	uint32_t         bucket_masks[64];
	pg_atomic_uint32 next_pin;
	pg_atomic_uint32 next_partition;
	dsa_pointer      matched_bitmap_dp;
	pg_atomic_uint32 unmatched_cursor;
	pg_atomic_uint32 matched_build_rows;
	uint8_t          is_subpartition;
	uint8_t          is_skew_chunk;
	uint8_t          is_final_skew_chunk;
	uint8_t          _sub_pad[5];
	dsa_pointer      sub_build_key_first_dp;
	dsa_pointer      sub_build_row_first_dp;
	dsa_pointer      skew_probe_state_dp;
	uint64_t         skew_probe_state_words;
	int64_t          perfect_min_key;
	uint32_t         perfect_range;
	pg_atomic_uint32 perfect_has_duplicates;
	uint8_t          perfect_hash_enabled;
	uint8_t          _perfect_pad[7];
};

struct HashJoinPartition {
	dsa_pointer build_keys_dp;
	dsa_pointer build_rows_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	dsa_pointer build_row_slots_dp;
	dsa_pointer build_row_local_idxs_dp;
	dsa_pointer hash_table_dp;
	dsa_pointer hash_links_dp;
	dsa_pointer hash_salts_dp;
	dsa_pointer hash_key_values_dp;
	uint64_t    directory_charged_bytes;
	uint32_t    hash_table_capacity;
	uint32_t    row_count;
};

struct HashJoinSharedPayload {
	LWLock           mutex;
	uint64_t         directory_charged_bytes;
	uint64_t         owner_tag;
	uint32_t         local_state_slot_count;
	uint32_t         build_partition_count;
	uint32_t         hash_table_capacity;
	uint8_t          radix_bits;
	bool             combined;
	bool             build_rows_use_keys;
	bool             finalized;
	bool             partition_probe_mode;
	uint8_t          _pad0[3];
	pg_atomic_uint32 release_state;
	pg_atomic_uint32 build_has_null_key;
	pg_atomic_uint32 combine_prepare_state;
	uint32_t         combined_row_count;
	uint32_t         combined_key_heap_used;
	uint32_t         combined_row_heap_used;
	dsa_pointer      local_build_registry_dp;
	dsa_pointer      build_keys_dp;
	dsa_pointer      build_rows_dp;
	dsa_pointer      hash_table_dp;
	dsa_pointer      hash_buckets_dp;
	dsa_pointer      hash_links_dp;
	dsa_pointer      hash_salts_dp;
	dsa_pointer      partitions_dp;
	uint32_t         partition_mask;
	uint32_t         partition_shift;
	pg_atomic_uint32 combine_partitions_done;
	pg_atomic_uint32 finalize_partitions_done;
	dsa_pointer      segment_arena_dp;
	dsa_pointer      build_key_refs_dp;
	dsa_pointer      build_row_refs_dp;
	uint32_t         segmented_row_count;
	bool             segmented_build;
	bool             direct_segmented_build;
	uint8_t          _segmented_pad[2];
	int64_t          build_key_min;
	int64_t          build_key_max;
	uint64_t         build_non_null_key_rows;
	uint8_t          build_key_range_tracked;
	uint8_t          _key_range_pad[7];
};

}  // namespace pg_yaap::pipeline
