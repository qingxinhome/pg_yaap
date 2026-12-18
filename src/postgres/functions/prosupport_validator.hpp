#pragma once

#include "expression/expression.hpp"

#include <cstdint>
#include <functional>

extern "C" {
struct ErrorData;
struct FuncExpr;
}

namespace yaap::postgres {

/*
 * Executes PostgreSQL's SupportRequestSimplify callback for `func_oid` (if one
 * is registered in pg_proc.prosupport) inside a short-lived scratch
 * MemoryContext and ResourceOwner guarded by PG_TRY().
 *
 * `build_fcall` runs inside the temporary MemoryContext and builds the probe
 * FuncExpr node. Returns true if no prosupport exists or if prosupport
 * completes without error; returns false on ordinary domain/simplification
 * errors (after flushing PG error state). Fatal cancel/shutdown/OOM errors are
 * copied into TopMemoryContext and returned via `out_rethrow_edata` (or thrown
 * as PgKernelErrorException when `out_rethrow_edata == nullptr`).
 */
bool RunPgProsupportSimplifyInSandbox(
	uint32_t func_oid,
	const std::function<::FuncExpr *()> &build_fcall,
	::ErrorData **out_rethrow_edata = nullptr);

bool VerifyBoundFuncProsupportSimplify(const yaap::BoundFunctionExpression &fn);

}  // namespace yaap::postgres
