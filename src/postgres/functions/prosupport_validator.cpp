extern "C" {
#include "postgres.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "nodes/makefuncs.h"
#include "nodes/primnodes.h"
#include "nodes/supportnodes.h"
#include "utils/elog.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/resowner.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/functions/function_binder.hpp"
#include "postgres/functions/prosupport_validator.hpp"

#include <cstring>

namespace yaap::postgres {

bool
RunPgProsupportSimplifyInSandbox(
	uint32_t func_oid,
	const std::function<::FuncExpr *()> &build_fcall,
	::ErrorData **out_rethrow_edata)
{
	if (out_rethrow_edata != nullptr)
		*out_rethrow_edata = nullptr;
	if (!OidIsValid(static_cast<Oid>(func_oid)))
		return true;

	const std::function<::FuncExpr *()> *volatile builder_ptr = &build_fcall;
	volatile bool ok = true;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	MemoryContext volatile tmp_mcxt = nullptr;
	ResourceOwner volatile saved_resowner = CurrentResourceOwner;
	ResourceOwner volatile tmp_resowner = nullptr;
	ErrorData *volatile rethrow_edata = nullptr;

	PG_TRY();
	{
		const Oid prosupport = get_func_support(static_cast<Oid>(func_oid));
		if (OidIsValid(prosupport))
		{
			tmp_mcxt = AllocSetContextCreate(
				saved_mcxt, "yaap_prosupport_verify", ALLOCSET_SMALL_SIZES);
			tmp_resowner = ResourceOwnerCreate(saved_resowner, "yaap_prosupport_verify");
			CurrentResourceOwner = tmp_resowner;
			MemoryContextSwitchTo(tmp_mcxt);

			FuncExpr *fcall = (*builder_ptr)();
			if (fcall != nullptr)
			{
				SupportRequestSimplify req;
				req.type = T_SupportRequestSimplify;
				req.root = nullptr;
				req.fcall = fcall;
				(void) OidFunctionCall1(prosupport, PointerGetDatum(&req));
			}

			MemoryContextSwitchTo(saved_mcxt);
			CurrentResourceOwner = saved_resowner;
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
			ResourceOwnerDelete(tmp_resowner);
			tmp_resowner = nullptr;
			MemoryContextDelete(tmp_mcxt);
			tmp_mcxt = nullptr;
		}
	}
	PG_CATCH();
	{
		const int errcode_val = geterrcode();
		if (errcode_val == ERRCODE_QUERY_CANCELED ||
			errcode_val == ERRCODE_ADMIN_SHUTDOWN ||
			errcode_val == ERRCODE_OUT_OF_MEMORY)
		{
			MemoryContextSwitchTo(TopMemoryContext);
			rethrow_edata = CopyErrorData();
		}
		CurrentResourceOwner = saved_resowner;
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		if (tmp_resowner != nullptr)
		{
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
			ResourceOwnerDelete(tmp_resowner);
			tmp_resowner = nullptr;
		}
		if (tmp_mcxt != nullptr)
		{
			MemoryContextDelete(tmp_mcxt);
			tmp_mcxt = nullptr;
		}
		ok = false;
	}
	PG_END_TRY();

	if (rethrow_edata != nullptr)
	{
		if (out_rethrow_edata != nullptr)
			*out_rethrow_edata = rethrow_edata;
		else
			throw PgKernelErrorException(rethrow_edata);
	}
	return ok;
}

void
TryRunPgProsupportRewriteInSandbox(
	uint32_t func_oid,
	const std::function<::FuncExpr *()> &build_fcall,
	::Node **out_simplified,
	::ErrorData **out_rethrow_edata)
{
	if (out_simplified != nullptr)
		*out_simplified = nullptr;
	if (out_rethrow_edata != nullptr)
		*out_rethrow_edata = nullptr;
	if (out_simplified == nullptr || !OidIsValid(static_cast<Oid>(func_oid)))
		return;

	const std::function<::FuncExpr *()> *volatile builder_ptr = &build_fcall;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	MemoryContext volatile tmp_mcxt = nullptr;
	ResourceOwner volatile saved_resowner = CurrentResourceOwner;
	ResourceOwner volatile tmp_resowner = nullptr;
	ErrorData *volatile rethrow_edata = nullptr;
	::Node *volatile simplified_copy = nullptr;

	PG_TRY();
	{
		const Oid prosupport = get_func_support(static_cast<Oid>(func_oid));
		if (OidIsValid(prosupport))
		{
			tmp_mcxt = AllocSetContextCreate(
				saved_mcxt, "yaap_prosupport_rw", ALLOCSET_SMALL_SIZES);
			tmp_resowner = ResourceOwnerCreate(saved_resowner, "yaap_prosupport_rw");
			CurrentResourceOwner = tmp_resowner;
			MemoryContextSwitchTo(tmp_mcxt);

			FuncExpr *fcall = (*builder_ptr)();
			if (fcall != nullptr)
			{
				SupportRequestSimplify req;
				req.type = T_SupportRequestSimplify;
				req.root = nullptr;
				req.fcall = fcall;
				Expr *simp = reinterpret_cast<Expr *>(
					DatumGetPointer(OidFunctionCall1(prosupport, PointerGetDatum(&req))));
				if (simp != nullptr &&
					reinterpret_cast<::Node *>(simp) != reinterpret_cast<::Node *>(fcall))
				{
					MemoryContextSwitchTo(saved_mcxt);
					simplified_copy = static_cast<::Node *>(copyObjectImpl(simp));
				}
			}

			MemoryContextSwitchTo(saved_mcxt);
			CurrentResourceOwner = saved_resowner;
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
			ResourceOwnerDelete(tmp_resowner);
			tmp_resowner = nullptr;
			MemoryContextDelete(tmp_mcxt);
			tmp_mcxt = nullptr;
		}
	}
	PG_CATCH();
	{
		const int errcode_val = geterrcode();
		if (errcode_val == ERRCODE_QUERY_CANCELED ||
			errcode_val == ERRCODE_ADMIN_SHUTDOWN ||
			errcode_val == ERRCODE_OUT_OF_MEMORY)
		{
			MemoryContextSwitchTo(TopMemoryContext);
			rethrow_edata = CopyErrorData();
		}
		CurrentResourceOwner = saved_resowner;
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		if (tmp_resowner != nullptr)
		{
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
			ResourceOwnerDelete(tmp_resowner);
			tmp_resowner = nullptr;
		}
		if (tmp_mcxt != nullptr)
		{
			MemoryContextDelete(tmp_mcxt);
			tmp_mcxt = nullptr;
		}
		simplified_copy = nullptr;
	}
	PG_END_TRY();

	if (rethrow_edata != nullptr)
	{
		if (out_rethrow_edata != nullptr)
			*out_rethrow_edata = rethrow_edata;
		else
			throw PgKernelErrorException(rethrow_edata);
	}
	if (simplified_copy != nullptr)
		*out_simplified = simplified_copy;
}

bool
VerifyBoundFuncProsupportSimplify(const yaap::BoundFunctionExpression &fn)
{
	if (fn.bound_fn.provider != yaap::core::FunctionProviderKind::HOST_ADAPTER ||
		!fn.bound_fn.properties.has_support_fn ||
		fn.bound_fn.host_payload.size() != sizeof(PgFuncBindingPayload))
	{
		return true;
	}
	auto unwrap_const = [](const yaap::Expression *e) -> const yaap::BoundConstantExpression * {
		while (e && e->type == yaap::ExpressionType::BOUND_CAST)
		{
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*e);
			if (cast.bound_fn.IsNative() &&
				(cast.bound_fn.native_kernel_id == yaap::core::NativeKernelId::kCastReinterpret ||
				 (cast.bound_fn.native_kernel_id == yaap::core::NativeKernelId::kCastIntToInt &&
				  cast.child &&
				  cast.child->return_type.StoragePhysicalType() <= cast.return_type.StoragePhysicalType())))
			{
				e = cast.child.get();
			}
			else
			{
				break;
			}
		}
		if (e && e->type == yaap::ExpressionType::BOUND_CONSTANT)
			return static_cast<const yaap::BoundConstantExpression *>(e);
		return nullptr;
	};

	PgFuncBindingPayload payload{};
	std::memcpy(&payload, fn.bound_fn.host_payload.data(), sizeof(payload));
	if (payload.func_oid == 0 || fn.children.size() != payload.n_args || fn.children.size() > 16)
		return true;

	struct ConstArgSpec {
		bool is_const = false;
		bool is_null = false;
		Oid oid = InvalidOid;
		int32 typmod = -1;
		int64_t i64 = 0;
	};
	ConstArgSpec specs[16]{};
	bool has_const_int_or_bool = false;
	for (size_t i = 0; i < fn.children.size(); ++i)
	{
		specs[i].oid = static_cast<Oid>(payload.arg_codecs[i].pg_type_oid);
		specs[i].typmod = payload.arg_codecs[i].pg_typmod;
		if (!OidIsValid(specs[i].oid))
			return true;
		if (const auto *c = unwrap_const(fn.children[i].get()))
		{
			if (c->IsNull())
			{
				specs[i].is_const = true;
				specs[i].is_null = true;
			}
			else if ((specs[i].oid == INT4OID || specs[i].oid == INT2OID ||
					  specs[i].oid == INT8OID || specs[i].oid == BOOLOID) &&
					 c->val.HasInt64())
			{
				specs[i].is_const = true;
				specs[i].i64 = c->val.GetInt64();
				has_const_int_or_bool = true;
			}
		}
	}
	if (!has_const_int_or_bool)
		return true;

	const size_t nargs = fn.children.size();
	return RunPgProsupportSimplifyInSandbox(
		payload.func_oid,
		[&]() -> ::FuncExpr * {
			List *arg_list = NIL;
			for (size_t i = 0; i < nargs; ++i)
			{
				Node *arg_node = nullptr;
				if (specs[i].is_const && specs[i].is_null)
				{
					arg_node = reinterpret_cast<Node *>(
						makeNullConst(specs[i].oid, specs[i].typmod, InvalidOid));
				}
				else if (specs[i].is_const)
				{
					int16 typlen = 4;
					bool typbyval = true;
					get_typlenbyval(specs[i].oid, &typlen, &typbyval);
					Datum d = Int64GetDatum(specs[i].i64);
					if (specs[i].oid == INT4OID)
						d = Int32GetDatum(static_cast<int32>(specs[i].i64));
					else if (specs[i].oid == INT2OID)
						d = Int16GetDatum(static_cast<int16>(specs[i].i64));
					else if (specs[i].oid == BOOLOID)
						d = BoolGetDatum(specs[i].i64 != 0);
					arg_node = reinterpret_cast<Node *>(
						makeConst(specs[i].oid, specs[i].typmod, InvalidOid, typlen, d, false, typbyval));
				}
				else
				{
					Param *prm = makeNode(Param);
					prm->paramkind = PARAM_EXTERN;
					prm->paramid = static_cast<int>(i + 1);
					prm->paramtype = specs[i].oid;
					prm->paramtypmod = specs[i].typmod;
					prm->paramcollid = static_cast<Oid>(payload.input_collid);
					prm->location = -1;
					arg_node = reinterpret_cast<Node *>(prm);
				}
				arg_list = lappend(arg_list, arg_node);
			}
			FuncExpr *fexpr = makeFuncExpr(
				static_cast<Oid>(payload.func_oid),
				static_cast<Oid>(payload.return_codec.pg_type_oid),
				arg_list,
				InvalidOid,
				static_cast<Oid>(payload.input_collid),
				COERCE_EXPLICIT_CALL);
			fexpr->funcvariadic = (payload.fn_variadic != 0);
			return fexpr;
		},
		nullptr);
}

}  // namespace yaap::postgres
