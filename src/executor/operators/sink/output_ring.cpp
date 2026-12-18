#include "operators/sink/output_ring.hpp"

#include <algorithm>

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "storage/ipc.h"
#include "storage/latch.h"
#include "storage/lwlock.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "utils/elog.h"
#include "utils/wait_event.h"
}

#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/execution_trace.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline {

namespace {

static uint32 wait_event_output = 0;

static inline void
WakeLeaderProcess(ExecCtx &ctx)
{
	if (ctx.control == nullptr || ctx.control->leader_pid == 0 ||
	    ctx.control->leader_pid == MyProcPid)
		return;
	PGPROC *leader = BackendPidGetProc(ctx.control->leader_pid);
	if (leader != nullptr)
		SetLatch(&leader->procLatch);
}

static inline uint32_t
ComputeRingSlotCount(ExecCtx &ctx) noexcept
{
	return std::clamp<uint32_t>(2u * ExecutionWorkerCount(ctx), 4u, kMaxOutputRingSlots);
}

}  // namespace

void
InitializeOutputRingLocked(ExecCtx &ctx,
                           OutputSharedPayload *payload,
                           const TupleDataLayout *layout,
                           dsa_pointer layout_dp)
{
	if (payload->ring_initialized != 0 || payload->ring_needed == 0)
		return;

	const uint32_t slot_count = ComputeRingSlotCount(ctx);
	const uint32_t default_heap = TupleDataCollectionDefaultHeapCapacity(
		layout, kOutputRingSlotRowCapacity);

	payload->slot_count = slot_count;
	payload->default_heap_capacity = default_heap;
	payload->free_count = 0;
	payload->ready_head = 0;
	payload->ready_tail = 0;
	payload->ready_count = 0;
	payload->waiting_workers = 0;
	pg_atomic_write_u32(&payload->ready_slots_approx, 0);

	for (uint32_t i = 0; i < slot_count; ++i)
	{
		const dsa_pointer tdc_dp = TupleDataCollectionAllocate(
			ctx.dsa, kOutputRingSlotRowCapacity, layout->row_width, default_heap);
		if (!DsaPointerIsValid(tdc_dp))
			YAAP_ERROR("pg_yaap: failed to allocate output ring slot %u", i);
		auto *tdc = ResolveOutputRingTdc(ctx.dsa, tdc_dp);
		TupleDataCollectionInit(tdc, kOutputRingSlotRowCapacity,
			layout->row_width, layout_dp, default_heap);
		payload->slot_tdcs[i] = tdc_dp;
		payload->free_stack[i] = i;
		payload->free_count = i + 1;
	}
	payload->ring_initialized = 1;
}

bool
AcquireOutputRingFreeSlot(ExecCtx &ctx,
                          OutputSharedPayload *payload,
                          OutputLocalState &local)
{
	if (wait_event_output == 0)
		wait_event_output = WaitEventExtensionNew("pg_yaap output");

	for (;;)
	{
		if (pg_atomic_read_u32(&payload->receiver_done) != 0 || PipelineCancelRequested(ctx))
			return false;

		YaapLWLockAcquireTraced(&payload->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
		if (pg_atomic_read_u32(&payload->receiver_done) != 0)
		{
			LWLockRelease(&payload->mutex);
			return false;
		}
		if (payload->free_count > 0)
		{
			const uint32_t slot_idx = payload->free_stack[--payload->free_count];
			const dsa_pointer tdc_dp = payload->slot_tdcs[slot_idx];
			LWLockRelease(&payload->mutex);

			local.leased_slot = slot_idx;
			local.leased_tdc = ResolveOutputRingTdc(ctx.dsa, tdc_dp);
			local.leased_oversized =
				local.leased_tdc->heap_capacity > payload->default_heap_capacity;
			return true;
		}

		/* Reset MyLatch before registering wait so any concurrent Leader
		 * WakeRegisteredWorkers() arriving after unlock cannot be missed. */
		ResetLatch(MyLatch);
		payload->waiting_workers++;
		LWLockRelease(&payload->mutex);

		WakeLeaderProcess(ctx);

		auto ring_wait = YaapTraceWaitBegin(
			YaapTraceCategory::SYNC,
			YaapTraceWaitKind::OUTPUT_RING_BACKPRESSURE,
			payload->slot_count);
		const int rc = WaitLatch(MyLatch,
			WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH,
			1L,
			wait_event_output);
		YaapTraceWaitEnd(&ring_wait);
		ResetLatch(MyLatch);

		YaapLWLockAcquireTraced(&payload->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
		if (payload->waiting_workers > 0)
			payload->waiting_workers--;
		LWLockRelease(&payload->mutex);

		if (rc & WL_POSTMASTER_DEATH)
			proc_exit(1);

		CHECK_FOR_INTERRUPTS();
		if (ctx.control != nullptr && ctx.control->leader_pid != 0 &&
		    ctx.control->leader_pid != MyProcPid &&
		    BackendPidGetProc(ctx.control->leader_pid) == nullptr)
			return false;
	}
}

bool
PublishOutputRingLeasedSlot(ExecCtx &ctx,
                            OutputSharedPayload *payload,
                            OutputLocalState &local)
{
	if (local.leased_slot == UINT32_MAX)
		return pg_atomic_read_u32(&payload->receiver_done) == 0;

	const uint32_t slot_idx = local.leased_slot;
	TupleDataCollection *tdc = local.leased_tdc;
	const uint32_t rows = tdc != nullptr ? pg_atomic_read_u32(&tdc->row_count) : 0;

	bool wake_leader = false;
	bool keep_running = true;

	YaapLWLockAcquireTraced(&payload->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
	const bool done = pg_atomic_read_u32(&payload->receiver_done) != 0;
	if (done || rows == 0)
	{
		if (tdc != nullptr)
			ResetOutputRingSlotTdc(tdc);
		payload->free_stack[payload->free_count++] = slot_idx;
		keep_running = !done;
	}
	else
	{
		const uint32_t prev_ready = payload->ready_count;
		payload->ready_ring[payload->ready_tail] = slot_idx;
		payload->ready_tail = (payload->ready_tail + 1) % payload->slot_count;
		payload->ready_count++;
		pg_atomic_write_u32(&payload->ready_slots_approx, payload->ready_count);
		wake_leader = (prev_ready == 0 || payload->free_count <= 1);
	}
	LWLockRelease(&payload->mutex);

	local.leased_slot = UINT32_MAX;
	local.leased_tdc = nullptr;
	local.leased_oversized = false;

	if (wake_leader)
		WakeLeaderProcess(ctx);
	return keep_running;
}

void
ReleaseOutputRingSlots(dsa_area *dsa, OutputSharedPayload *payload)
{
	if (dsa == nullptr || payload == nullptr || payload->ring_initialized == 0)
		return;
	for (uint32_t i = 0; i < payload->slot_count && i < kMaxOutputRingSlots; ++i)
	{
		if (DsaPointerIsValid(payload->slot_tdcs[i]))
		{
			dsa_free(dsa, payload->slot_tdcs[i]);
			payload->slot_tdcs[i] = InvalidDsaPointer;
		}
	}
	payload->ring_initialized = 0;
}

}  // namespace pg_yaap::pipeline
