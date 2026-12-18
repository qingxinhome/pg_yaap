#include "operators/sort_window/window_partition.hpp"

extern "C" {
#include "miscadmin.h"
#include "utils/elog.h"
}

#include "runtime/cancel.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline::window_detail {

namespace {

inline uint64_t
MixHash64(uint64_t h, uint64_t v) noexcept
{
	h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
	return h;
}

}  // namespace

uint64_t
HashChunkPartitionKeys(const TupleDataLayout *layout,
                       const uint16_t *part_keys,
                       uint16_t n_part_keys,
                       const PipelineChunk &in,
                       uint16_t row)
{
	uint64_t h = 0xcbf29ce484222325ULL;
	for (uint16_t k = 0; k < n_part_keys; ++k)
	{
		const uint16_t col_idx = part_keys[k];
		const TdcColumnDesc &col = layout->columns[col_idx];
		const uint16_t slot = col.src_col_idx;
		if (in.is_null(slot, row))
		{
			h = MixHash64(h, 0x55aa55aa55aa55aaULL ^ col_idx);
			continue;
		}
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
				h = MixHash64(h, static_cast<uint64_t>(in.get_uint8(slot, row)));
				break;
			case TdcColumnKind::INT16:
				h = MixHash64(h, static_cast<uint64_t>(static_cast<int64_t>(in.get_int16(slot, row))));
				break;
			case TdcColumnKind::INT32:
				h = MixHash64(h, static_cast<uint64_t>(static_cast<uint32_t>(in.get_int32(slot, row))));
				break;
			case TdcColumnKind::UINT32:
				h = MixHash64(h, static_cast<uint64_t>(in.get_uint32(slot, row)));
				break;
			case TdcColumnKind::INT64:
				h = MixHash64(h, static_cast<uint64_t>(in.get_int64(slot, row)));
				break;
			case TdcColumnKind::INT128:
			{
				const NumericWideInt v = in.get_int128(slot, row);
				h = MixHash64(h, static_cast<uint64_t>(v));
				h = MixHash64(h, static_cast<uint64_t>(v >> 64));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float f = in.get_float32(slot, row);
				if (f == 0.0f) f = 0.0f;
				uint32_t bits = 0;
				if (::yaap::core::kernels::FloatIsNanBits(f))
					bits = 0x7fc00000U;
				else
					std::memcpy(&bits, &f, sizeof(bits));
				h = MixHash64(h, static_cast<uint64_t>(bits));
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double d = in.get_double(slot, row);
				if (d == 0.0) d = 0.0;
				uint64_t bits = 0;
				if (::yaap::core::kernels::DoubleIsNanBits(d))
					bits = 0x7ff8000000000000ULL;
				else
					std::memcpy(&bits, &d, sizeof(bits));
				h = MixHash64(h, bits);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef ref = in.get_string_ref(slot, row);
				const char *ptr = in.get_string_ptr(slot, row);
				if ((col.flags & kTdcColFlagIsInterval) != 0)
				{
					h = MixHash64(h, yaap::core::HashIntervalBytes(ptr, ref.len));
					break;
				}
				uint32_t len = ref.len;
				if ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0 && ptr != nullptr)
				{
					while (len > 0 && ptr[len - 1] == ' ')
						--len;
				}
				uint64_t sh = 14695981039346656037ULL;
				for (uint32_t j = 0; j < len; ++j)
				{
					sh ^= static_cast<uint8_t>(ptr[j]);
					sh *= 1099511628211ULL;
				}
				h = MixHash64(h, sh ^ len);
				break;
			}
		}
	}
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdULL;
	h ^= h >> 33;
	return h;
}

void
SpillWindowSegments(ExecCtx &ctx, dsa_pointer arena_dp, dsa_pointer first_desc_dp, bool force)
{
	if (ctx.control == nullptr)
		return;
	(void) buffer::YaapSegmentSpillPublishedChain(
		ctx.dsa, ResolveWindowBufferState(ctx), arena_dp, first_desc_dp,
		&ctx.control->spill_fileset, ctx.mcxt, "win", force,
		/*stop_when_under_soft_limit=*/false);
}

void
AcquireWindowSegmentRead(ExecCtx &ctx,
                         dsa_pointer arena_dp,
                         buffer::YaapSharedSegmentDesc *segment,
                         buffer::YaapSharedSegmentReadLease *lease)
{
	if (segment == nullptr)
		YAAP_ERROR("pg_yaap: window segment descriptor missing");
	const buffer::YaapSegmentHandle handle{
		segment->arena_id, segment->segment_id, segment->generation};
	buffer::YaapSegmentAcquireReadOrReload(
		ctx.dsa,
		ResolveWindowBufferState(ctx),
		arena_dp,
		ctx.control != nullptr ? ctx.control->large_shared_segment_arena_root : InvalidDsaPointer,
		ctx.control != nullptr ? ctx.control->shared_segment_arena_root : InvalidDsaPointer,
		ctx.control != nullptr ? &ctx.control->spill_fileset : nullptr,
		ctx.mcxt,
		segment,
		handle,
		lease,
		[&]() {
			yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			if (PipelineCancelRequested(ctx))
				YAAP_ERROR_CODE(ERRCODE_QUERY_CANCELED, "pg_yaap: window segment reload canceled");
			ctx.PollLeaderWork();
			pg_usleep(200L);
		},
		"window segment");
}

void
EnsureWindowWriterInitialized(ExecCtx &ctx,
                              const WindowGlobalSinkState &global,
                              WindowLocalSinkState &local,
                              uint32_t part,
                              dsa_pointer arena_dp)
{
	if (local.initialized[part])
		return;
	const TupleDataLayout *layout = global.layout;
	const auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
	const uint32_t row_w = std::max<uint32_t>(1u, layout->row_width);
	const size_t usable = arena->segment_size > offsetof(TupleDataCollection, rows)
		? arena->segment_size - offsetof(TupleDataCollection, rows) : 0;
	uint32_t rows = static_cast<uint32_t>(std::min<size_t>(65535u, std::max<size_t>(1u, usable / row_w)));
	while (rows > 1 && TupleDataCollectionAllocSize(rows, layout->row_width,
			TupleDataCollectionDefaultHeapCapacity(layout, rows)) > arena->segment_size)
		rows = std::max<uint32_t>(1u, rows / 2u);
	while (rows < 65535u)
	{
		const uint32_t next = std::min<uint32_t>(65535u, rows + std::max<uint32_t>(1u, rows / 4u));
		if (next == rows || TupleDataCollectionAllocSize(next, layout->row_width,
				TupleDataCollectionDefaultHeapCapacity(layout, next)) > arena->segment_size)
			break;
		rows = next;
	}
	uint32_t heap_cap = TupleDataCollectionDefaultHeapCapacity(layout, rows);
	if (heap_cap > 0)
	{
		const size_t fixed = offsetof(TupleDataCollection, rows) +
			static_cast<size_t>(rows) * layout->row_width;
		if (arena->segment_size > fixed)
			heap_cap = static_cast<uint32_t>(arena->segment_size - fixed);
	}
	buffer::YaapSegmentedTdcInit(&local.writers[part], arena_dp, global.layout_dp,
		ExecutionPartialSlot(ctx), layout->row_width, rows, heap_cap, 0, "window partition");
	local.initialized[part] = 1;
}

void
AcquireWindowTdcAppendSlot(ExecCtx &ctx,
                           buffer::YaapBufferSharedState *budget,
                           buffer::YaapSegmentedTdc &writer,
                           uint32_t heap,
                           TupleDataCollection **out_store,
                           uint8_t **out_row)
{
	if (writer.active.IsValid())
	{
		auto *active_store = buffer::YaapSegmentedTdcResolveStore(ctx.dsa,
			buffer::YaapSegmentedRowHandle{writer.active, 0}, writer.arena_dp);
		if (active_store != nullptr && !TupleDataCollectionHasSpaceForAppend(active_store, heap))
		{
			const buffer::YaapSegmentHandle prev_active = writer.active;
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
			if (budget != nullptr && ctx.control != nullptr &&
			    buffer::YaapBufferOverSoftLimit(budget))
			{
				auto *prev_seg = buffer::YaapSharedSegmentResolve(
					ctx.dsa, writer.arena_dp, prev_active);
				if (prev_seg != nullptr)
				{
					(void) buffer::YaapSegmentSpillSingleIfPublished(
						ctx.dsa, budget, writer.arena_dp, prev_seg,
						&ctx.control->spill_fileset, ctx.mcxt, "win");
				}
			}
		}
	}
	buffer::YaapSegmentedRowHandle handle{};
	if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
	{
		const buffer::YaapSegmentHandle prev_active = writer.active;
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
		if (prev_active.IsValid() && budget != nullptr && ctx.control != nullptr)
		{
			auto *prev_seg = buffer::YaapSharedSegmentResolve(
				ctx.dsa, writer.arena_dp, prev_active);
			if (prev_seg != nullptr)
			{
				(void) buffer::YaapSegmentSpillSingleIfPublished(
					ctx.dsa, budget, writer.arena_dp, prev_seg,
					&ctx.control->spill_fileset, ctx.mcxt, "win");
			}
		}
		auto *first_seg = writer.first.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first) : nullptr;
		if (first_seg != nullptr)
			SpillWindowSegments(ctx, writer.arena_dp, first_seg->self_dp, true);
		if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
		{
			if (budget != nullptr && ctx.control != nullptr)
			{
				(void) buffer::YaapSegmentEvictFromArenas(
					ctx.dsa,
					budget,
					ctx.control->large_shared_segment_arena_root,
					ctx.control->shared_segment_arena_root,
					&ctx.control->spill_fileset,
					ctx.mcxt,
					1024u * 1024u);
			}
			if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
				YAAP_ERROR("pg_yaap: window memory budget exhausted");
		}
	}
}

void
CopyRowValueToOutput(const TupleDataLayout *layout,
                     uint16_t src_col_idx,
                     const WindowRowPtr &src_row,
                     yaap::core::PhysicalType out_phys,
                     bool out_is_decimal,
                     WindowFuncOutputCol &dst,
                     size_t dst_idx)
{
	using yaap::core::PhysicalType;
	const PhysicalType out_bank = yaap::core::CanonicalBankType(out_phys);
	bool is_null = false;
	if (out_bank == PhysicalType::STRING)
	{
		const char *p = nullptr;
		uint32_t len = 0;
		ReadRowAsString(layout, src_col_idx, src_row, p, len, is_null);
		dst.str_vals[dst_idx] = {p, len};
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else if (out_bank == PhysicalType::FLOAT32 || out_bank == PhysicalType::FLOAT64)
	{
		const double v = ReadRowAsDouble(layout, src_col_idx, src_row, is_null);
		dst.double_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else if (out_bank == PhysicalType::INT128 ||
	         (out_bank == PhysicalType::INT64 && out_is_decimal))
	{
		const NumericWideInt v = ReadRowAsWideInt(layout, src_col_idx, src_row, is_null);
		dst.wide_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else
	{
		const int64_t v = ReadRowAsInt64(layout, src_col_idx, src_row, is_null);
		dst.int64_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
}

}  // namespace pg_yaap::pipeline::window_detail
