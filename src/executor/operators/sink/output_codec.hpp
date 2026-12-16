#pragma once

/*
 * operators/sink/output_codec.hpp
 *
 * PostgreSQL output column codec resolution and Datum encoding from both
 * TupleDataCollection rows (worker ring drain) and columnar PipelineChunks
 * (zero-copy leader direct emit).
 */

extern "C" {
#include "postgres.h"
#include "access/tupdesc.h"
}

#include <cstdint>

#include "common/pipeline_types.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/plan/operator_descriptor.hpp"

namespace pg_yaap::pipeline {

bool ResolveOutputRowValueLocation(const TupleDataLayout *layout,
                                   uint16_t chunk_slot,
                                   TdcColumnKind expected_kind,
                                   const TdcColumnDesc *&column,
                                   const TdcAggregateDesc *&aggregate) noexcept;

yaap::postgres::PgColumnCodecSpec ResolveOutputCodecSpec(const ColumnSchema &col,
                                                         Form_pg_attribute attr);

Datum EncodeOutputColumnFromRow(const ColumnSchema &col,
                                const yaap::postgres::PgColumnCodecSpec &spec,
                                const TupleDataLayout *layout,
                                const TupleDataCollection *tdc,
                                const uint8_t *row_ptr);

Datum EncodeOutputColumnFromChunk(const ColumnSchema &col,
                                  const yaap::postgres::PgColumnCodecSpec &spec,
                                  int16_t scale,
                                  const PipelineChunk &chunk,
                                  uint16_t row_idx);

}  // namespace pg_yaap::pipeline
