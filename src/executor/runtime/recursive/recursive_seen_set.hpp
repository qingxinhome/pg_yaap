#pragma once

/*
 * runtime/recursive/recursive_seen_set.hpp
 *
 * Leader-local open-addressing hash set backed by palloc'd TupleDataCollection
 * blocks in a dedicated child MemoryContext for WITH RECURSIVE ... UNION dedup.
 */

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <cstddef>
#include <cstdint>

#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace pg_yaap::pipeline::recursive {

class RecursiveSeenSet {
public:
	struct Entry {
		uint64_t hash = 0;
		uint32_t block_idx = 0;
		uint32_t row_idx = UINT32_MAX;
	};

	RecursiveSeenSet(MemoryContext mcxt,
	                 const TupleDataLayout *layout,
	                 dsa_pointer layout_dp);

	bool InsertIfNovel(const PipelineChunk &chunk,
	                   uint16_t chunk_row_idx,
	                   TupleDataCollection **out_blk,
	                   const uint8_t **out_row_ptr);

private:
	void EnsureBlockCapacity(uint32_t req_heap);
	void ResizeTable(size_t new_cap);

	MemoryContext mcxt_;
	const TupleDataLayout *layout_;
	dsa_pointer layout_dp_;
	PgVector<TupleDataCollection *> blocks_;
	PgVector<Entry> table_;
	size_t size_ = 0;
};

}  // namespace pg_yaap::pipeline::recursive
