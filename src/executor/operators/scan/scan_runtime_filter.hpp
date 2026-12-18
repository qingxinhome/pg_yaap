#pragma once

/*
 * operators/scan/scan_runtime_filter.hpp
 *
 * HashJoin Runtime Filter (Bloom + Min/Max) attachment and vectorized
 * tuple-header batch screening on already-pinned heap pages for ExecSeqScan.
 */

extern "C" {
#include "postgres.h"
#include "access/htup.h"
#include "storage/block.h"
#include "storage/bufpage.h"
#include "storage/off.h"
#include "utils/dsa.h"
}

#include <cstdint>

#include "operators/scan/exec_seq_scan.hpp"

namespace pg_yaap::pipeline::seq_scan_detail {

void InitSeqScanActiveRuntimeFilters(SeqScanLocalState &local,
                                     dsa_area *dsa,
                                     const SeqScanRuntimeFilterDesc *runtime_filters,
                                     uint8_t n_runtime_filters);

uint16_t FilterPageHeadersByRuntimeFilters(HeapTupleHeader *hdrs,
                                           uint16_t n,
                                           Page page,
                                           OffsetNumber *offnums,
                                           BlockNumber blkno,
                                           Oid table_oid,
                                           SeqScanLocalState &local);

}  // namespace pg_yaap::pipeline::seq_scan_detail
