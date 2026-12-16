#pragma once

/*
 * operators/sort_window/window_kernels.hpp
 *
 * Per-partition-run Window Function evaluation engine (ranking, lead/lag,
 * first/last/nth_value, and ROWS / RANGE / GROUPS frame aggregates with
 * exclusion slices and sliding-window accelerators).
 */

#include <cstddef>
#include <cstdint>

#include "operators/sort_window/window_frame.hpp"

namespace pg_yaap::pipeline::window_detail {

void EvaluateWindowFuncOnRun(const TupleDataLayout *layout,
                             const SortKeyDesc *order_keys,
                             uint16_t n_order_keys,
                             const WindowFuncDesc &wf,
                             const PgVector<WindowRowPtr> &rows,
                             size_t run_start,
                             size_t run_end,
                             const WindowRunPeerInfo *peer_info,
                             WindowAccelScratch &accel,
                             WindowFuncOutputCol &out);

}  // namespace pg_yaap::pipeline::window_detail
