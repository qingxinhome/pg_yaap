extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/pg_scalar_function.hpp"
#include "host_adapter_init.h"
#include "optimizer/trace_logger.hpp"

namespace {

void
HostTraceLog(const char *msg)
{
	if (pg_yaap_trace_hooks && msg != nullptr)
		elog(LOG, "%s", msg);
}

bool
HostTraceEnabled()
{
	return pg_yaap_trace_hooks;
}

}  // namespace

extern "C" void
pg_yaap_init_host_adapter(void)
{
	static const yaap::postgres::PgHostRuntimeBridge bridge;
	yaap::postgres::RegisterPgChunkAllocator();
	yaap::core::RegisterHostRuntimeBridge(&bridge);
	yaap::SetOptimizerTraceLogger(HostTraceLog, HostTraceEnabled);
}
