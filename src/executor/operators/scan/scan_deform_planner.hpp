#pragma once

/*
 * operators/scan/scan_deform_planner.hpp
 *
 * DeformProgram planning, adaptive two-stage PREWHERE / single-pass deform
 * mode selection, LLVM JIT deformer attachment, and chunk slot bindings for
 * ExecSeqScan.
 *
 * Intentionally independent of HeapScanDesc buffer pins and MVCC visibility.
 */

extern "C" {
#include "postgres.h"
#include "access/tupdesc.h"
#include "utils/memutils.h"
}

#include <cstdint>

#include "operators/scan/exec_seq_scan.hpp"

namespace pg_yaap::pipeline::seq_scan_detail {

bool SeqScanTraceEnabled(const ExecCtx &ctx) noexcept;

int16_t ResolveLeafAttno(int16_t parent_attno,
                         const int16_t *attno_map,
                         uint16_t attno_map_len) noexcept;

void BuildDeformBindings(const SchemaDescriptor *out_schema,
                         SeqScanLocalState &local,
                         PipelineChunk &out,
                         DeformBindings &bindings);

void BuildFilterDeformBindings(const FilterInputDesc *inputs,
                               uint16_t n_inputs,
                               SeqScanLocalState &local,
                               DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> &qchunk,
                               DeformBindings &bindings);

void BuildSinglePassDeformBindings(const SchemaDescriptor *out_schema,
                                   SeqScanLocalState &local,
                                   PipelineChunk &out,
                                   DeformBindings &bindings);

void EnsureSeqScanDeformersBuilt(const ExecCtx &ctx,
                                 const SeqScanGlobalState &global,
                                 SeqScanLocalState &local,
                                 const SchemaDescriptor *out_schema,
                                 const FilterInputDesc *filter_inputs,
                                 uint16_t n_filter_inputs,
                                 const yaap::core::ExprProgram &filter_program,
                                 MemoryContext parent_mcxt);

void MaybeAdaptSeqScanDeformMode(const ExecCtx &ctx,
                                 const SeqScanGlobalState &global,
                                 SeqScanLocalState &local,
                                 const SchemaDescriptor *out_schema,
                                 const FilterInputDesc *filter_inputs,
                                 uint16_t n_filter_inputs,
                                 bool zero_col_output,
                                 bool emit_rowref,
                                 uint16_t rowref_chunk_slot,
                                 MemoryContext parent_mcxt);

}  // namespace pg_yaap::pipeline::seq_scan_detail
