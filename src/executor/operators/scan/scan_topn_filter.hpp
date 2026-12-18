#pragma once

/*
 * operators/scan/scan_topn_filter.hpp
 *
 * Dynamic Top-N prefix cutoff filter attachment and tuple-header batch
 * screening on already-pinned heap pages for ExecSeqScan.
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

void InitSeqScanActiveTopNFilter(SeqScanLocalState &local,
                                 const ExecSeqScan::TopNFilterBinding &topn_filter);

uint16_t FilterPageHeadersByTopNFilter(HeapTupleHeader *hdrs,
                                       uint16_t n,
                                       Page page,
                                       OffsetNumber *offnums,
                                       BlockNumber blkno,
                                       Oid table_oid,
                                       SeqScanLocalState &local,
                                       const ExecSeqScan::TopNFilterBinding &binding,
                                       dsa_area *dsa);

}  // namespace pg_yaap::pipeline::seq_scan_detail
