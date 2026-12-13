extern "C" {
#include "postgres.h"

#include "datatype/timestamp.h"
#include "miscadmin.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "postgres/compat/pg_compat.h"
}

#include "vector/yaap_jit_shm_cache.hpp"

#include <cstdlib>
#include <cstring>

namespace pg_yaap {

namespace {

static constexpr uint32_t kShmCacheMagic          = 0x594A4F43u; /* 'YJOC' */
static constexpr uint32_t kShmCacheFormatVersion  = 2u;
static constexpr uint32_t kNumSlots               = 2048u;       /* power of 2 */
static constexpr uint32_t kSlotMask               = kNumSlots - 1u;
static constexpr uint32_t kMaxProbeSteps          = 16u;
static constexpr uint64_t kRingCapacityBytes      = 8ULL * 1024ULL * 1024ULL; /* 8 MiB */
static constexpr size_t   kMaxSingleObjectBytes   = 256u * 1024u;             /* 256 KiB */
static constexpr int64_t  kMaxSingleFlightWaitUs  = 250000;   /* 250 ms */
static constexpr int64_t  kStaleCompileTimeoutUs  = 1000000;  /* 1000 ms */
static constexpr long     kWaitPollSleepUs        = 200;      /* 0.2 ms */

enum SlotState : uint8_t {
	kSlotEmpty     = 0,
	kSlotCompiling = 1,
	kSlotReady     = 2,
};

struct alignas(64) YaapJitShmSlot {
	uint64_t key_hash;
	uint64_t ring_start; /* monotonic logical byte offset in [0, +inf) */
	uint32_t obj_len;
	uint32_t kind_tag;
	int32_t  compiler_pid;
	uint8_t  state;
	uint8_t  _pad[3];
	int64_t  compile_start_us;
	uint64_t last_access_seq;
};

struct alignas(64) YaapJitShmSegment {
	LWLock   lock;
	uint32_t magic;
	uint32_t format_version;
	uint32_t abi_version;
	uint32_t _reserved;
	uint64_t ring_write_pos;
	uint64_t access_clock;
	uint64_t hits;
	uint64_t misses;
	uint64_t stores;
	uint64_t single_flight_waits;
	YaapJitShmSlot slots[kNumSlots];
	alignas(64) uint8_t ring[kRingCapacityBytes];
};

struct OwnedClaim {
	uint64_t key_hash = 0;
	uint32_t kind_tag = 0;
	bool     active = false;
};

static constexpr size_t kMaxOwnedClaims = 8;
static OwnedClaim g_owned_claims[kMaxOwnedClaims];
static YaapJitShmSegment *g_shm_seg = nullptr;
static bool g_shm_exit_hook_registered = false;

static void
init_shm_cache_segment(void *ptr)
{
	auto *seg = static_cast<YaapJitShmSegment *>(ptr);
	std::memset(seg, 0, offsetof(YaapJitShmSegment, ring));
	const int tranche_id = pg_yaap_compat_jit_shm_cache_tranche_id();
	LWLockInitialize(&seg->lock, tranche_id);
	seg->magic = kShmCacheMagic;
	seg->format_version = kShmCacheFormatVersion;
	seg->abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
}

static void
shm_cache_on_proc_exit(int /*code*/, Datum /*arg*/)
{
	pg_yaap_jit_shm_cache_abort_owned_claims();
}

static YaapJitShmSegment *
ensure_shm_segment_attached() noexcept
{
	if (g_shm_seg != nullptr)
		return g_shm_seg;
	if (!IsUnderPostmaster && MyProc == nullptr)
		return nullptr;

	bool found = false;
	void *raw = nullptr;
	PG_TRY();
	{
		/* Ensure tranche name is registered in this backend before attaching lock. */
		(void) pg_yaap_compat_jit_shm_cache_tranche_id();
		raw = pg_yaap_compat_get_named_dsm_segment(
			"pg_yaap_deform_jit_obj_cache_v2",
			sizeof(YaapJitShmSegment),
			init_shm_cache_segment,
			&found);
	}
	PG_CATCH();
	{
		LWLockReleaseAll();
		FlushErrorState();
		raw = nullptr;
	}
	PG_END_TRY();

	if (raw == nullptr)
		return nullptr;

	auto *seg = static_cast<YaapJitShmSegment *>(raw);
	if (seg->magic != kShmCacheMagic ||
		seg->format_version != kShmCacheFormatVersion ||
		seg->abi_version != YAAP_JIT_PROVIDER_ABI_VERSION)
		return nullptr;

	if (!g_shm_exit_hook_registered)
	{
		before_shmem_exit(shm_cache_on_proc_exit, (Datum) 0);
		g_shm_exit_hook_registered = true;
	}
	g_shm_seg = seg;
	return seg;
}

static inline bool
slot_ring_bytes_alive(const YaapJitShmSegment *seg, const YaapJitShmSlot &s) noexcept
{
	if (s.state != kSlotReady || s.obj_len == 0 || s.obj_len > kRingCapacityBytes)
		return false;
	const uint64_t end_pos = s.ring_start + static_cast<uint64_t>(s.obj_len);
	if (end_pos > seg->ring_write_pos)
		return false;
	return (seg->ring_write_pos - s.ring_start) <= kRingCapacityBytes;
}

static inline void
copy_from_ring(const YaapJitShmSegment *seg,
			   uint64_t ring_start,
			   uint32_t len,
			   uint8_t *dst) noexcept
{
	const uint64_t off = ring_start & (kRingCapacityBytes - 1ULL);
	const uint64_t first = kRingCapacityBytes - off;
	if (static_cast<uint64_t>(len) <= first)
	{
		std::memcpy(dst, seg->ring + off, len);
	}
	else
	{
		std::memcpy(dst, seg->ring + off, static_cast<size_t>(first));
		std::memcpy(dst + first, seg->ring, static_cast<size_t>(len - first));
	}
}

static inline void
copy_to_ring(YaapJitShmSegment *seg,
			 uint64_t ring_start,
			 const uint8_t *src,
			 uint32_t len) noexcept
{
	const uint64_t off = ring_start & (kRingCapacityBytes - 1ULL);
	const uint64_t first = kRingCapacityBytes - off;
	if (static_cast<uint64_t>(len) <= first)
	{
		std::memcpy(seg->ring + off, src, len);
	}
	else
	{
		std::memcpy(seg->ring + off, src, static_cast<size_t>(first));
		std::memcpy(seg->ring, src + first, static_cast<size_t>(len - first));
	}
}

static void
record_owned_claim(uint64_t key_hash, uint32_t kind_tag) noexcept
{
	for (auto &c : g_owned_claims)
	{
		if (c.active && c.key_hash == key_hash && c.kind_tag == kind_tag)
			return;
	}
	for (auto &c : g_owned_claims)
	{
		if (!c.active)
		{
			c.key_hash = key_hash;
			c.kind_tag = kind_tag;
			c.active = true;
			return;
		}
	}
}

static void
clear_owned_claim(uint64_t key_hash, uint32_t kind_tag) noexcept
{
	for (auto &c : g_owned_claims)
	{
		if (c.active && c.key_hash == key_hash && c.kind_tag == kind_tag)
			c.active = false;
	}
}

static inline uint32_t
base_slot_index(uint64_t key_hash, uint32_t kind_tag) noexcept
{
	uint64_t mixed = key_hash ^ (static_cast<uint64_t>(kind_tag) * 0x9e3779b97f4a7c15ULL);
	mixed ^= (mixed >> 33);
	mixed *= 0xff51afd7ed558ccdULL;
	mixed ^= (mixed >> 33);
	return static_cast<uint32_t>(mixed) & kSlotMask;
}

static inline bool
compiler_is_alive_and_fresh(const YaapJitShmSlot &s, TimestampTz now_us) noexcept
{
	if (s.compiler_pid <= 0)
		return false;
	if (s.compiler_pid != MyProcPid && BackendPidGetProc(s.compiler_pid) == nullptr)
		return false;
	if (now_us > s.compile_start_us &&
		(now_us - s.compile_start_us) > kStaleCompileTimeoutUs)
		return false;
	return true;
}

static bool
shm_cache_lookup_impl(uint64_t key_hash,
					  uint32_t kind_tag,
					  const void **out_bytes,
					  size_t *out_len,
					  void **out_lease)
{
	YaapJitShmSegment *seg = ensure_shm_segment_attached();
	if (seg == nullptr || MyProc == nullptr)
		return false;

	const uint32_t base = base_slot_index(key_hash, kind_tag);
	const TimestampTz wait_start_us = GetCurrentTimestamp();
	const TimestampTz wait_deadline_us = wait_start_us + kMaxSingleFlightWaitUs;
	bool counted_wait = false;

	for (;;)
	{
		/* Fast shared-lock check for READY hit or active single-flight compiler */
		bool need_exclusive = false;
		bool wait_for_peer = false;

		LWLockAcquire(&seg->lock, LW_SHARED);
		for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
		{
			const YaapJitShmSlot &s = seg->slots[(base + step) & kSlotMask];
			if (s.state == kSlotEmpty)
			{
				need_exclusive = true;
				break;
			}
			if (s.key_hash == key_hash && s.kind_tag == kind_tag)
			{
				if (s.state == kSlotReady && slot_ring_bytes_alive(seg, s))
				{
					uint8_t *buf = static_cast<uint8_t *>(std::malloc(s.obj_len));
					if (buf != nullptr)
					{
						const uint32_t len = s.obj_len;
						copy_from_ring(seg, s.ring_start, len, buf);
						LWLockRelease(&seg->lock);
						/* Best-effort hit counter bump under exclusive lock */
						LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
						++seg->hits;
						LWLockRelease(&seg->lock);
						*out_bytes = buf;
						*out_len = len;
						*out_lease = buf;
						return true;
					}
					LWLockRelease(&seg->lock);
					return false;
				}
				if (s.state == kSlotCompiling && s.compiler_pid != MyProcPid)
				{
					const TimestampTz now_us = GetCurrentTimestamp();
					if (compiler_is_alive_and_fresh(s, now_us))
					{
						if (now_us < wait_deadline_us)
						{
							wait_for_peer = true;
						}
						else
						{
							/* Waiter timed out while original compiler is still healthy:
							 * fall back to local compile WITHOUT hijacking compiler_pid. */
							LWLockRelease(&seg->lock);
							LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
							++seg->misses;
							LWLockRelease(&seg->lock);
							return false;
						}
					}
					else
					{
						need_exclusive = true;
					}
					break;
				}
				need_exclusive = true;
				break;
			}
		}
		if (!wait_for_peer)
			need_exclusive = true;
		LWLockRelease(&seg->lock);

		if (wait_for_peer)
		{
			if (!counted_wait)
			{
				counted_wait = true;
				LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
				++seg->single_flight_waits;
				LWLockRelease(&seg->lock);
			}
			pg_usleep(kWaitPollSleepUs);
			continue;
		}

		if (need_exclusive)
		{
			LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
			const TimestampTz now_us = GetCurrentTimestamp();
			int32_t target_idx = -1;
			int32_t first_free_or_dead_idx = -1;
			int32_t lru_idx = static_cast<int32_t>(base);
			uint64_t lru_seq = UINT64_MAX;
			bool retry_wait = false;

			for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
			{
				const uint32_t idx = (base + step) & kSlotMask;
				YaapJitShmSlot &s = seg->slots[idx];

				if (s.state != kSlotEmpty && s.key_hash == key_hash && s.kind_tag == kind_tag)
				{
					if (s.state == kSlotReady && slot_ring_bytes_alive(seg, s))
					{
						uint8_t *buf = static_cast<uint8_t *>(std::malloc(s.obj_len));
						if (buf != nullptr)
						{
							const uint32_t len = s.obj_len;
							copy_from_ring(seg, s.ring_start, len, buf);
							s.last_access_seq = ++seg->access_clock;
							++seg->hits;
							LWLockRelease(&seg->lock);
							*out_bytes = buf;
							*out_len = len;
							*out_lease = buf;
							return true;
						}
						LWLockRelease(&seg->lock);
						return false;
					}
					if (s.state == kSlotCompiling && s.compiler_pid != MyProcPid &&
						compiler_is_alive_and_fresh(s, now_us))
					{
						if (now_us < wait_deadline_us)
						{
							if (!counted_wait)
							{
								counted_wait = true;
								++seg->single_flight_waits;
							}
							retry_wait = true;
						}
						else
						{
							++seg->misses;
						}
						LWLockRelease(&seg->lock);
						if (retry_wait)
							break;
						return false;
					}
					target_idx = static_cast<int32_t>(idx);
					break;
				}

				if (first_free_or_dead_idx < 0)
				{
					if (s.state == kSlotEmpty ||
						(s.state == kSlotReady && !slot_ring_bytes_alive(seg, s)) ||
						(s.state == kSlotCompiling && !compiler_is_alive_and_fresh(s, now_us)))
					{
						first_free_or_dead_idx = static_cast<int32_t>(idx);
					}
				}
				if (s.state != kSlotCompiling && s.last_access_seq < lru_seq)
				{
					lru_seq = s.last_access_seq;
					lru_idx = static_cast<int32_t>(idx);
				}
			}

			if (retry_wait)
			{
				pg_usleep(kWaitPollSleepUs);
				continue;
			}

			if (target_idx < 0)
				target_idx = (first_free_or_dead_idx >= 0) ? first_free_or_dead_idx : lru_idx;

			YaapJitShmSlot &claim = seg->slots[target_idx];
			if (claim.state == kSlotCompiling &&
				claim.compiler_pid != MyProcPid &&
				compiler_is_alive_and_fresh(claim, now_us))
			{
				/* All 16 probe slots are actively compiling on live peers: fall back locally. */
				++seg->misses;
				LWLockRelease(&seg->lock);
				return false;
			}

			claim.key_hash = key_hash;
			claim.ring_start = 0;
			claim.obj_len = 0;
			claim.kind_tag = kind_tag;
			claim.compiler_pid = MyProcPid;
			claim.state = kSlotCompiling;
			claim.compile_start_us = now_us;
			claim.last_access_seq = ++seg->access_clock;
			++seg->misses;
			LWLockRelease(&seg->lock);

			record_owned_claim(key_hash, kind_tag);
			return false;
		}
	}
}

/*
 * Note: All callbacks below are invoked across C++ / std::lock_guard frames in
 * yaap_llvmjit.dylib. Never allow a PostgreSQL siglongjmp (ereport/ERROR) to
 * unwind out of these callbacks.
 */
static bool
shm_cache_lookup_cb(void * /*user_ctx*/,
					uint64_t key_hash,
					uint32_t kind_tag,
					const void **out_bytes,
					size_t *out_len,
					void **out_lease)
{
	*out_bytes = nullptr;
	*out_len = 0;
	*out_lease = nullptr;

	volatile bool hit = false;
	PG_TRY();
	{
		hit = shm_cache_lookup_impl(key_hash, kind_tag, out_bytes, out_len, out_lease);
	}
	PG_CATCH();
	{
		LWLockReleaseAll();
		FlushErrorState();
		if (*out_lease != nullptr)
			std::free(*out_lease);
		*out_bytes = nullptr;
		*out_len = 0;
		*out_lease = nullptr;
		hit = false;
	}
	PG_END_TRY();
	return hit;
}

static void
shm_cache_release_cb(void * /*user_ctx*/, void *lease)
{
	if (lease != nullptr)
		std::free(lease);
}

static void
shm_cache_store_cb(void * /*user_ctx*/,
				   uint64_t key_hash,
				   uint32_t kind_tag,
				   const void *bytes,
				   size_t len)
{
	clear_owned_claim(key_hash, kind_tag);
	if (bytes == nullptr || len == 0 || len > kMaxSingleObjectBytes)
		return;

	PG_TRY();
	{
		YaapJitShmSegment *seg = ensure_shm_segment_attached();
		if (seg != nullptr && MyProc != nullptr)
		{
			const uint32_t base = base_slot_index(key_hash, kind_tag);
			const TimestampTz now_us = GetCurrentTimestamp();

			LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
			int32_t target_idx = -1;
			int32_t first_free_idx = -1;
			int32_t lru_idx = static_cast<int32_t>(base);
			uint64_t lru_seq = UINT64_MAX;
			bool already_ready = false;

			for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
			{
				const uint32_t idx = (base + step) & kSlotMask;
				YaapJitShmSlot &s = seg->slots[idx];
				if (s.state != kSlotEmpty && s.key_hash == key_hash && s.kind_tag == kind_tag)
				{
					if (s.state == kSlotReady && slot_ring_bytes_alive(seg, s))
						already_ready = true;
					target_idx = static_cast<int32_t>(idx);
					break;
				}
				if (first_free_idx < 0 &&
					(s.state == kSlotEmpty ||
					 (s.state == kSlotReady && !slot_ring_bytes_alive(seg, s)) ||
					 (s.state == kSlotCompiling && !compiler_is_alive_and_fresh(s, now_us))))
				{
					first_free_idx = static_cast<int32_t>(idx);
				}
				if (s.state != kSlotCompiling && s.last_access_seq < lru_seq)
				{
					lru_seq = s.last_access_seq;
					lru_idx = static_cast<int32_t>(idx);
				}
			}

			if (!already_ready)
			{
				if (target_idx < 0)
					target_idx = (first_free_idx >= 0) ? first_free_idx : lru_idx;

				YaapJitShmSlot &dst = seg->slots[target_idx];
				if (!(dst.state == kSlotCompiling &&
					  dst.compiler_pid != MyProcPid &&
					  compiler_is_alive_and_fresh(dst, now_us)))
				{
					const uint32_t ulen = static_cast<uint32_t>(len);
					const uint64_t start_pos = seg->ring_write_pos;
					copy_to_ring(seg, start_pos, static_cast<const uint8_t *>(bytes), ulen);
					seg->ring_write_pos = start_pos + static_cast<uint64_t>(ulen);

					dst.key_hash = key_hash;
					dst.ring_start = start_pos;
					dst.obj_len = ulen;
					dst.kind_tag = kind_tag;
					dst.compiler_pid = 0;
					dst.state = kSlotReady;
					dst.last_access_seq = ++seg->access_clock;
					++seg->stores;
				}
			}
			LWLockRelease(&seg->lock);
		}
	}
	PG_CATCH();
	{
		LWLockReleaseAll();
		FlushErrorState();
	}
	PG_END_TRY();
}

static void
shm_cache_abort_cb(void * /*user_ctx*/, uint64_t key_hash, uint32_t kind_tag)
{
	clear_owned_claim(key_hash, kind_tag);
	if (g_shm_seg == nullptr || MyProc == nullptr)
		return;

	PG_TRY();
	{
		const uint32_t base = base_slot_index(key_hash, kind_tag);
		LWLockAcquire(&g_shm_seg->lock, LW_EXCLUSIVE);
		for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
		{
			YaapJitShmSlot &s = g_shm_seg->slots[(base + step) & kSlotMask];
			if (s.state == kSlotCompiling &&
				s.key_hash == key_hash &&
				s.kind_tag == kind_tag &&
				s.compiler_pid == MyProcPid)
			{
				std::memset(&s, 0, sizeof(s));
				break;
			}
		}
		LWLockRelease(&g_shm_seg->lock);
	}
	PG_CATCH();
	{
		LWLockReleaseAll();
		FlushErrorState();
	}
	PG_END_TRY();
}

static const YaapJitObjCacheCallbacks kShmCacheCallbacks = {
	nullptr,
	shm_cache_lookup_cb,
	shm_cache_store_cb,
	shm_cache_release_cb,
	shm_cache_abort_cb
};

}  // namespace

const YaapJitObjCacheCallbacks *
pg_yaap_jit_shm_cache_callbacks() noexcept
{
	return &kShmCacheCallbacks;
}

void
pg_yaap_jit_shm_cache_abort_owned_claims() noexcept
{
	bool any_active = false;
	for (const auto &c : g_owned_claims)
	{
		if (c.active)
		{
			any_active = true;
			break;
		}
	}
	if (!any_active)
		return;

	if (g_shm_seg != nullptr && MyProc != nullptr)
	{
		PG_TRY();
		{
			LWLockAcquire(&g_shm_seg->lock, LW_EXCLUSIVE);
			for (auto &c : g_owned_claims)
			{
				if (!c.active)
					continue;
				const uint32_t base = base_slot_index(c.key_hash, c.kind_tag);
				for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
				{
					YaapJitShmSlot &s = g_shm_seg->slots[(base + step) & kSlotMask];
					if (s.state == kSlotCompiling &&
						s.key_hash == c.key_hash &&
						s.kind_tag == c.kind_tag &&
						s.compiler_pid == MyProcPid)
					{
						std::memset(&s, 0, sizeof(s));
						break;
					}
				}
				c.active = false;
			}
			LWLockRelease(&g_shm_seg->lock);
		}
		PG_CATCH();
		{
			LWLockReleaseAll();
			FlushErrorState();
			for (auto &c : g_owned_claims)
				c.active = false;
		}
		PG_END_TRY();
	}
	else
	{
		for (auto &c : g_owned_claims)
			c.active = false;
	}
}

bool
pg_yaap_jit_shm_cache_get_stats(YaapJitShmCacheStats *out_stats) noexcept
{
	if (out_stats == nullptr)
		return false;
	volatile bool ok = false;
	PG_TRY();
	{
		YaapJitShmSegment *seg = ensure_shm_segment_attached();
		if (seg != nullptr && MyProc != nullptr)
		{
			LWLockAcquire(&seg->lock, LW_SHARED);
			out_stats->hits = seg->hits;
			out_stats->misses = seg->misses;
			out_stats->stores = seg->stores;
			out_stats->single_flight_waits = seg->single_flight_waits;
			out_stats->ring_bytes_written = seg->ring_write_pos;
			LWLockRelease(&seg->lock);
			ok = true;
		}
	}
	PG_CATCH();
	{
		LWLockReleaseAll();
		FlushErrorState();
		ok = false;
	}
	PG_END_TRY();
	return ok;
}

}  // namespace pg_yaap
