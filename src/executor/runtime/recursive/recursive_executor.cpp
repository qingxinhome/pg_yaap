#include "runtime/recursive/recursive_executor.hpp"

namespace pg_yaap::pipeline::recursive {

bool
RunRecursiveExecutionSession(QueryDesc *queryDesc,
                             PgYaapQueryState *state,
                             const RecursiveSpoolOps &spool_ops,
                             const RecursiveSessionCallback &session_cb,
                             const char **failure_reason)
{
	if (failure_reason != nullptr)
		*failure_reason = nullptr;
	if (queryDesc == nullptr || state == nullptr || !session_cb)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: recursive execution session missing inputs";
		return false;
	}

	auto driver = [&](PipelineEpochRunner &runner) -> bool {
		RecursiveSpoolTracker tracker(runner, spool_ops);
		return session_cb(runner, tracker);
	};

	return PgYaapPipelineRunWithDriver(queryDesc, state, driver, failure_reason);
}

}  // namespace pg_yaap::pipeline::recursive
