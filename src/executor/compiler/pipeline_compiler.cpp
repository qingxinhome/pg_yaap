#include "compiler/pipeline_compiler_internal.hpp"
#include "expression/expr_compiler.hpp"
#include "optimizer/physical/physical_plan_printer.hpp"
#include "runtime/dsm_control.hpp"

extern "C" {
#include "storage/dsm.h"
#include "storage/shm_toc.h"
}

namespace pg_yaap {

using namespace compiler_detail;

namespace {

static bool
BuildFinalSortKeys(const PhysicalOrderBy &order,
				   const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
				   const std::vector<ColumnRef> &cols,
				   const std::vector<ColumnSchema> &schema,
				   std::vector<SortKeyDesc> &out)
{
	out.clear();
	for (size_t i = 0; i < order.orders.size(); ++i)
	{
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(order.orders[i]);
		uint16_t output_col_idx = UINT16_MAX;
		if (col_expr == nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer order rejected: order expr %zu is not a column ref", i);
			return false;
		}
		const ColumnSchema *col = nullptr;
		ColumnRef ref{};
		if (LookupNamedExprInputColumn(col_expr, outputs, cols, schema, ref, col) && col != nullptr)
		{
			for (size_t col_idx = 0; col_idx < cols.size() && col_idx < schema.size(); ++col_idx)
			{
				if (cols[col_idx] == ref)
				{
					output_col_idx = static_cast<uint16_t>(col_idx);
					break;
				}
			}
		}
		if (col == nullptr || output_col_idx == UINT16_MAX)
		{
			if (pg_yaap_trace_hooks)
			{
				elog(LOG,
					 "pg_yaap: optimizer order rejected: order expr %zu binding=(%zu,%zu) not found in output cols=%zu schema=%zu",
					 i,
					 col_expr->binding.table_index.index,
					 col_expr->binding.column_index.index,
					 cols.size(),
					 schema.size());
				if (outputs != nullptr)
				{
					for (size_t out_idx = 0; out_idx < outputs->size(); ++out_idx)
						elog(LOG,
							 "pg_yaap: optimizer order output[%zu]=%s.%s binding=(%zu,%zu)",
							 out_idx,
							 (*outputs)[out_idx].table_name.c_str(),
							 (*outputs)[out_idx].column_name.c_str(),
							 (*outputs)[out_idx].binding.table_index.index,
							 (*outputs)[out_idx].binding.column_index.index);
				}
			}
			return false;
		}
		const bool asc = (i < order.ascending.size()) ? order.ascending[i] : true;
		const bool nf = (i < order.nulls_first.size()) ? order.nulls_first[i] : false;
		const Oid sort_coll = NormalizeSortCollationOid(col_expr->return_type, col->logical_type);
		out.push_back(SortKeyDesc{sort_coll, output_col_idx, asc, nf, 0});
	}
	return true;
}

class ScopedExecutorState {
public:
	ScopedExecutorState()
	{
		estate_ = yaap::postgres::InvokePgKernelCall([]() {
			return CreateExecutorState();
		});
		old_mcxt_ = MemoryContextSwitchTo(estate_->es_query_cxt);
	}

	~ScopedExecutorState() noexcept
	{
		if (estate_ != nullptr)
		{
			MemoryContextSwitchTo(old_mcxt_);
			FreeExecutorState(estate_);
		}
	}

	EState *get() const noexcept { return estate_; }

	ScopedExecutorState(const ScopedExecutorState &) = delete;
	ScopedExecutorState &operator=(const ScopedExecutorState &) = delete;

private:
	EState *estate_ = nullptr;
	MemoryContext old_mcxt_ = nullptr;
};

bool
EvalSqlValueFunctionSpec(uint32_t op_tag,
						 uint32_t type_tag,
						 int32_t typmod,
						 const yaap::core::LogicalType &return_type,
						 const yaap::core::TypeRegistry &reg,
						 yaap::core::Value &out_val)
{
	SQLValueFunction svf{};
	svf.xpr.type = T_SQLValueFunction;
	svf.op = static_cast<SQLValueFunctionOp>(op_tag);
	svf.type = static_cast<Oid>(type_tag);
	svf.typmod = typmod;
	svf.location = -1;

	ScopedExecutorState estate_guard;
	struct EvalDatumResult {
		Datum datum;
		bool isnull;
	};
	const EvalDatumResult eval_res = yaap::postgres::InvokePgKernelCall([&]() {
		ExprState *exprstate = ExecInitExpr(reinterpret_cast<Expr *>(&svf), nullptr);
		bool isnull = false;
		Datum d = ExecEvalExprSwitchContext(
			exprstate, GetPerTupleExprContext(estate_guard.get()), &isnull);
		return EvalDatumResult{d, isnull};
	});
	std::string err;
	return yaap::postgres::PgEdgeCodec::DatumToValue(
		svf.type, svf.typmod, InvalidOid, eval_res.datum, eval_res.isnull,
		reg, nullptr, out_val, &err, &return_type);
}

bool
EvalSqlValueFunction(const yaap::BoundSqlValueExpression *sv,
					 const yaap::core::TypeRegistry &reg,
					 yaap::core::Value &out_val)
{
	if (sv == nullptr)
		return false;
	return EvalSqlValueFunctionSpec(sv->op_tag, sv->type_tag, sv->typmod, sv->return_type, reg, out_val);
}

bool
EvalBoundParamSpec(uint32_t param_id,
				   uint32_t type_tag,
				   int32_t typmod,
				   uint32_t collation_tag,
				   const yaap::core::LogicalType &return_type,
				   ParamListInfo params,
				   const yaap::core::TypeRegistry &reg,
				   yaap::core::Value &out_val)
{
	if (params == nullptr || param_id == 0 ||
		param_id > static_cast<uint32_t>(params->numParams))
		return false;

	ParamExternData pdata_buf;
	const ParamExternData *prm = nullptr;
	if (params->paramFetch != nullptr)
		prm = params->paramFetch(params, static_cast<int>(param_id), true, &pdata_buf);
	else
		prm = &params->params[static_cast<size_t>(param_id - 1)];

	if (prm == nullptr || !OidIsValid(prm->ptype) || prm->ptype != static_cast<Oid>(type_tag))
		return false;

	std::string err;
	const bool ok = yaap::postgres::PgEdgeCodec::DatumToValue(
		static_cast<Oid>(type_tag),
		typmod,
		static_cast<Oid>(collation_tag),
		prm->value,
		prm->isnull,
		reg,
		nullptr,
		out_val,
		&err,
		&return_type);
	if (!ok && pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: failed to convert runtime param $%u: %s", param_id, err.c_str());
	return ok;
}

bool
EvalBoundParam(const yaap::BoundParamExpression *p,
			   ParamListInfo params,
			   const yaap::core::TypeRegistry &reg,
			   yaap::core::Value &out_val)
{
	if (p == nullptr)
		return false;
	return EvalBoundParamSpec(p->param_id, p->type_tag, p->typmod, p->collation_tag, p->return_type, params, reg, out_val);
}

}  // namespace

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle)
{
	if (!bundle.cached_explain_text.empty())
		return bundle.cached_explain_text;
	if (bundle.physical_plan == nullptr)
		return "NULL";
	std::string out;
	out += "\n";
	out += yaap::FormatPhysicalPlanTree(*bundle.physical_plan);
	if (!out.empty() && out.back() == '\n')
		out.pop_back();
	if (bundle.precompiled_cache != nullptr && !bundle.precompiled_cache->cached_plan.empty())
		out += compiler_detail::FormatCompiledPipelineSummary(bundle.precompiled_cache->cached_plan);
	return out;
}

namespace {

void
CollectParamsFromExpr(const yaap::Expression *expr, RuntimeParamCollector &collector)
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		{
			uint32_t slot = 0;
			yaap::core::LogicalType lt{};
			(void) collector.Bind(*expr, slot, lt);
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			for (const auto &ch : fn.children)
				CollectParamsFromExpr(ch.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children)
				CollectParamsFromExpr(ch.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &cs = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : cs.case_checks)
			{
				CollectParamsFromExpr(chk.when_expr.get(), collector);
				CollectParamsFromExpr(chk.then_expr.get(), collector);
			}
			CollectParamsFromExpr(cs.else_expr.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
			CollectParamsFromExpr(cast.child.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			for (const auto &ch : agg.children)
				CollectParamsFromExpr(ch.get(), collector);
			CollectParamsFromExpr(agg.filter_expr.get(), collector);
			for (const auto &ok : agg.order_by)
				CollectParamsFromExpr(ok.expr.get(), collector);
			for (const auto &da : agg.direct_args)
				CollectParamsFromExpr(da.get(), collector);
			break;
		}
		default:
			break;
	}
}

void
CollectParamsFromPlan(const yaap::PhysicalOperator *op, RuntimeParamCollector &collector)
{
	if (op == nullptr)
		return;
	switch (op->type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
		{
			const auto &scan = static_cast<const PhysicalTableScan &>(*op);
			for (const Expression *e : scan.filters)
				CollectParamsFromExpr(e, collector);
			if (scan.access_path.IsIndexOrBitmap())
			{
				for (const auto &kb : scan.access_path.index_keys)
					for (const Expression *arg : kb.args)
						CollectParamsFromExpr(arg, collector);
				for (const auto &bn : scan.access_path.bitmap_nodes)
					for (const auto &kb : bn.keys)
						for (const Expression *arg : kb.args)
							CollectParamsFromExpr(arg, collector);
			}
			break;
		}
		case PhysicalOperatorType::PROJECTION:
		{
			const auto &proj = static_cast<const PhysicalProjection &>(*op);
			for (const Expression *e : proj.select_list)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::FILTER:
		{
			const auto &flt = static_cast<const PhysicalFilter &>(*op);
			for (const Expression *e : flt.expressions)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::HASH_JOIN:
		{
			const auto &join = static_cast<const PhysicalHashJoin &>(*op);
			for (const Expression *e : join.conditions)
				CollectParamsFromExpr(e, collector);
			for (const auto &kp : join.left_key_projections)
				CollectParamsFromExpr(kp.expr, collector);
			for (const auto &kp : join.right_key_projections)
				CollectParamsFromExpr(kp.expr, collector);
			break;
		}
		case PhysicalOperatorType::HASH_GROUP_BY:
		{
			const auto &agg = static_cast<const PhysicalHashAggregate &>(*op);
			for (const auto &pp : agg.pre_projections)
				CollectParamsFromExpr(pp.expr, collector);
			for (const Expression *e : agg.groups)
				CollectParamsFromExpr(e, collector);
			for (const Expression *e : agg.expressions)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::WINDOW:
		{
			const auto &win = static_cast<const PhysicalWindow &>(*op);
			for (const auto &pp : win.pre_projections)
				CollectParamsFromExpr(pp.expr, collector);
			for (const Expression *e : win.partitions)
				CollectParamsFromExpr(e, collector);
			for (const Expression *e : win.orders)
				CollectParamsFromExpr(e, collector);
			for (const auto &we : win.window_exprs)
			{
				for (const Expression *e : we.args)
					CollectParamsFromExpr(e, collector);
				CollectParamsFromExpr(we.filter_expr, collector);
			}
			break;
		}
		case PhysicalOperatorType::VALUES_SCAN:
		{
			const auto &vals = static_cast<const PhysicalValuesScan &>(*op);
			for (const auto &row : vals.rows)
				for (const Expression *e : row)
					CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::LIMIT:
		{
			const auto &lim = static_cast<const PhysicalLimit &>(*op);
			CollectParamsFromExpr(yaap::core::UnwrapLimitCoercionExpr(lim.limit_count), collector);
			CollectParamsFromExpr(yaap::core::UnwrapLimitCoercionExpr(lim.limit_offset), collector);
			break;
		}
		default:
			break;
	}
	for (const auto &ch : op->children)
		CollectParamsFromPlan(ch.get(), collector);
}

bool
ExprContainsRuntimeParam(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return false;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
			return true;
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			for (const auto &ch : fn.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &cs = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : cs.case_checks)
			{
				if (ExprContainsRuntimeParam(chk.when_expr.get()) ||
				    ExprContainsRuntimeParam(chk.then_expr.get()))
					return true;
			}
			return ExprContainsRuntimeParam(cs.else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ExprContainsRuntimeParam(
				static_cast<const yaap::BoundCastExpression &>(*expr).child.get());
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			for (const auto &ch : agg.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			if (ExprContainsRuntimeParam(agg.filter_expr.get()))
				return true;
			for (const auto &ok : agg.order_by)
				if (ExprContainsRuntimeParam(ok.expr.get()))
					return true;
			for (const auto &da : agg.direct_args)
				if (ExprContainsRuntimeParam(da.get()))
					return true;
			return false;
		}
		default:
			return false;
	}
}

bool
PlanRequiresRuntimeCompile(const yaap::PhysicalOperator *op)
{
	if (op == nullptr)
		return false;
	if (op->type == PhysicalOperatorType::RECURSIVE_CTE)
		return true;
	if (op->type == PhysicalOperatorType::TABLE_SCAN)
	{
		const auto &scan = static_cast<const PhysicalTableScan &>(*op);
		if (scan.is_partitioned)
		{
			for (const Expression *f : scan.filters)
				if (ExprContainsRuntimeParam(f))
					return true;
		}
	}
	for (const auto &ch : op->children)
		if (PlanRequiresRuntimeCompile(ch.get()))
			return true;
	return false;
}

}  // namespace

bool
PreCompileOptimizerPlan(OptimizerPlanBundle &bundle, std::string *out_failure_reason)
{
	if (out_failure_reason != nullptr)
		out_failure_reason->clear();
	if (bundle.physical_plan == nullptr)
	{
		if (out_failure_reason != nullptr)
			*out_failure_reason = "physical plan is null";
		return false;
	}

	auto cache = std::make_shared<PreCompiledPlanCache>();
	RuntimeParamCollector collector;
	CollectParamsFromPlan(bundle.physical_plan.get(), collector);

	if (!PlanRequiresRuntimeCompile(bundle.physical_plan.get()))
	{
		auto heap_res = yaap::core::ChunkMemoryResource::FromOps(
			&yaap::core::DefaultChunkAllocatorOps(), nullptr);
		compiler_detail::PipelineGraphBuilder builder(heap_res);
		compiler_detail::CompiledStream root_stream;
		yaap::core::RuntimeParamBinder param_binder =
			[&](const yaap::Expression &expr,
			    uint32_t &out_slot_idx,
			    yaap::core::LogicalType &out_type) -> bool {
				return collector.Bind(expr, out_slot_idx, out_type);
			};
		const bool multi_worker = pg_yaap_parallel_max_workers > 1;
		const bool partition_probe = pg_yaap_hash_join_partition_probe;
		std::string compile_reason;
		compiler_detail::LoweringContext lctx{
			bundle.type_registry,
			&builder,
			nullptr,
			nullptr,
			nullptr,
			nullptr,
			&param_binder,
			nullptr,
			&compile_reason,
			multi_worker,
			partition_probe};
		if (compiler_detail::CompileOptimizerNode(*bundle.physical_plan, lctx, root_stream) &&
		    root_stream.valid() &&
		    compiler_detail::AttachOutputSink(root_stream, lctx))
		{
			auto frozen = builder.Finalize(root_stream.pipeline_id);
			if (!frozen.empty())
			{
				cache->cached_plan = std::move(frozen);
				cache->cached_multi_worker = multi_worker;
				cache->cached_partition_probe = partition_probe;
			}
		}
		if (cache->cached_plan.empty())
		{
			if (out_failure_reason != nullptr)
			{
				*out_failure_reason = !compile_reason.empty()
					? std::move(compile_reason)
					: "plan-time pipeline lowering produced empty FrozenCompiledPlan";
			}
			return false;
		}
	}

	cache->param_specs = std::move(collector.specs);
	bundle.precompiled_cache = std::move(cache);
	if (bundle.cached_explain_text.empty())
		bundle.cached_explain_text = DescribeOptimizerPlan(bundle);
	return true;
}

yaap::core::FrozenCompiledPlan
CompileOptimizerPlan(QueryDesc *queryDesc,
					 PgYaapQueryState *state,
					 const OptimizerPlanBundle &bundle,
					 std::string *out_failure_reason)
{
	return CompileOptimizerPlanWithExternalCtes(queryDesc, state, bundle, nullptr, out_failure_reason);
}

namespace compiler_detail {

bool
RuntimeParamCollector::Bind(const yaap::Expression &expr,
							uint32_t &out_slot_idx,
							yaap::core::LogicalType &out_type)
{
	yaap::core::RuntimeParamSpec spec{};
	if (expr.type == yaap::ExpressionType::BOUND_PARAM)
	{
		const auto *p = static_cast<const yaap::BoundParamExpression *>(&expr);
		spec.kind = yaap::core::RuntimeParamSourceKind::PARAM_EXTERN;
		spec.param_id_or_op = p->param_id;
		spec.pg_type_tag = p->type_tag;
		spec.typmod = p->typmod;
		spec.collation_tag = p->collation_tag;
		spec.target_type = p->return_type;
	}
	else if (expr.type == yaap::ExpressionType::BOUND_SQL_VALUE)
	{
		const auto *sv = static_cast<const yaap::BoundSqlValueExpression *>(&expr);
		spec.kind = yaap::core::RuntimeParamSourceKind::SQL_VALUE_FUNC;
		spec.param_id_or_op = sv->op_tag;
		spec.pg_type_tag = sv->type_tag;
		spec.typmod = sv->typmod;
		spec.collation_tag = 0;
		spec.target_type = sv->return_type;
	}
	else
	{
		return false;
	}

	if (!spec.target_type.IsValid())
		return false;
	/* Normalize BPCHAR runtime parameters to STRING bank so multi-byte UTF-8
	 * values never truncate into single-byte INT8 bank. */
	if (spec.target_type.id == yaap::core::LogicalTypeId::BPCHAR &&
		spec.target_type.IsSingleByteChar())
		spec.target_type.flags &= ~yaap::core::kFlagBpcharSingleByte;

	for (const auto &existing : specs)
	{
		if (existing.kind == spec.kind &&
			existing.param_id_or_op == spec.param_id_or_op &&
			existing.pg_type_tag == spec.pg_type_tag &&
			existing.typmod == spec.typmod &&
			existing.collation_tag == spec.collation_tag &&
			existing.target_type.ExactEquals(spec.target_type))
		{
			out_slot_idx = existing.slot_idx;
			out_type = existing.target_type;
			return true;
		}
	}

	if (specs.size() >= UINT16_MAX)
		return false;
	spec.slot_idx = static_cast<uint16_t>(specs.size());
	specs.push_back(spec);
	out_slot_idx = spec.slot_idx;
	out_type = spec.target_type;
	return true;
}

bool
BindAndPublishRuntimeParams(QueryDesc *queryDesc,
							PgYaapQueryState *state,
							const yaap::core::TypeRegistry &reg,
							const std::vector<yaap::core::RuntimeParamSpec> &specs)
{
	if (state == nullptr || state->runtime_dsa == nullptr || state->runtime_dsm == nullptr)
		return specs.empty();

	shm_toc *toc = shm_toc_attach(pg_yaap::buffer::PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
	if (toc == nullptr)
		return specs.empty();
	auto *control = static_cast<pipeline::PipelineSharedControl *>(
		shm_toc_lookup(toc, pipeline::PIPELINE_DSM_KEY_CONTROL, true));
	if (control == nullptr)
		return specs.empty();

	/* Release any prior epoch's parameter table before publishing the new one. */
	if (DsaPointerIsValid(control->runtime_params_root))
	{
		dsa_free(state->runtime_dsa, control->runtime_params_root);
		control->runtime_params_root = InvalidDsaPointer;
	}
	control->num_runtime_params = 0;
	if (DsaPointerIsValid(control->runtime_param_str_root))
	{
		dsa_free(state->runtime_dsa, control->runtime_param_str_root);
		control->runtime_param_str_root = InvalidDsaPointer;
	}
	control->runtime_param_str_bytes = 0;

	if (specs.empty())
		return true;

	std::vector<yaap::core::RuntimeParamEntry> entries(specs.size());
	std::string str_blob;

	for (size_t i = 0; i < specs.size(); ++i)
	{
		const auto &spec = specs[i];
		yaap::core::Value val;
		bool eval_ok = false;
		if (spec.kind == yaap::core::RuntimeParamSourceKind::PARAM_EXTERN)
		{
			eval_ok = EvalBoundParamSpec(
				spec.param_id_or_op,
				spec.pg_type_tag,
				spec.typmod,
				spec.collation_tag,
				spec.target_type,
				queryDesc != nullptr ? queryDesc->params : nullptr,
				reg,
				val);
		}
		else if (spec.kind == yaap::core::RuntimeParamSourceKind::SQL_VALUE_FUNC)
		{
			eval_ok = EvalSqlValueFunctionSpec(
				spec.param_id_or_op,
				spec.pg_type_tag,
				spec.typmod,
				spec.target_type,
				reg,
				val);
		}
		if (!eval_ok)
			return false;

		yaap::core::RuntimeParamEntry ent{};
		const yaap::core::PhysicalType bank = spec.target_type.StoragePhysicalType();
		ent.bank_type = bank;
		if (val.IsNull())
		{
			ent.is_null = 1;
			entries[i] = ent;
			continue;
		}

		ent.is_null = 0;
		if (spec.target_type.id == yaap::core::LogicalTypeId::DECIMAL)
		{
			if (bank == yaap::core::PhysicalType::INT64)
			{
				int64_t v = 0;
				if (val.HasInt64())
					v = val.GetInt64();
				else if (val.HasInt128())
				{
					const NumericWideInt w = val.GetInt128();
					if (yaap::core::IsDecimalSpecial(w))
					{
						switch (yaap::core::DecimalClassify(w))
						{
							case yaap::core::DecimalSpecial::kNegInf: v = yaap::core::kDecimal64NegInfinity; break;
							case yaap::core::DecimalSpecial::kPosInf: v = yaap::core::kDecimal64Infinity; break;
							default: v = yaap::core::kDecimal64NaN; break;
						}
					}
					else if (yaap::core::DecimalFitsBank64(w))
						v = static_cast<int64_t>(WideIntLow64(w));
					else
						return false;
				}
				else
					return false;
				ent.val.i64 = v;
				ent.is_decimal_special = yaap::core::IsDecimalSpecial(v) ? 1 : 0;
			}
			else if (bank == yaap::core::PhysicalType::INT128)
			{
				NumericWideInt w{};
				if (val.HasInt128())
					w = val.GetInt128();
				else if (val.HasInt64())
					w = yaap::core::DecimalWiden(val.GetInt64());
				else
					return false;
				ent.val.i128 = w;
				ent.is_decimal_special = yaap::core::IsDecimalSpecial(w) ? 1 : 0;
			}
			else
				return false;
			entries[i] = ent;
			continue;
		}

		switch (bank)
		{
			case yaap::core::PhysicalType::INT8:
				if (!val.HasInt64())
					return false;
				ent.val.u8 = static_cast<uint8_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT16:
				if (!val.HasInt64())
					return false;
				ent.val.i16 = static_cast<int16_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT32:
				if (!val.HasInt64())
					return false;
				ent.val.i32 = static_cast<int32_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::UINT32:
				if (!val.HasInt64())
					return false;
				ent.val.u32 = static_cast<uint32_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT64:
				if (!val.HasInt64())
					return false;
				ent.val.i64 = val.GetInt64();
				break;
			case yaap::core::PhysicalType::INT128:
				if (val.HasInt128())
					ent.val.i128 = val.GetInt128();
				else if (val.HasInt64())
					ent.val.i128 = WideIntFromInt64(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::FLOAT32:
				if (val.HasFloat64())
					ent.val.f32 = static_cast<float>(val.GetFloat64());
				else if (val.HasInt64())
					ent.val.f32 = static_cast<float>(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::FLOAT64:
				if (val.HasFloat64())
					ent.val.f64 = val.GetFloat64();
				else if (val.HasInt64())
					ent.val.f64 = static_cast<double>(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::STRING:
			{
				if (!val.HasRawBytes())
					return false;
				const std::string &bytes = val.GetRawBytes();
				if (str_blob.size() + bytes.size() > UINT32_MAX)
					return false;
				ent.str_offset = static_cast<uint32_t>(str_blob.size());
				ent.str_len = static_cast<uint32_t>(bytes.size());
				if (!bytes.empty())
					str_blob.append(bytes.data(), bytes.size());
				break;
			}
			default:
				return false;
		}
		entries[i] = ent;
	}

	const dsa_pointer entries_dp = dsa_allocate0(
		state->runtime_dsa, sizeof(yaap::core::RuntimeParamEntry) * entries.size());
	if (!DsaPointerIsValid(entries_dp))
		return false;
	std::memcpy(
		dsa_get_address(state->runtime_dsa, entries_dp),
		entries.data(),
		sizeof(yaap::core::RuntimeParamEntry) * entries.size());

	dsa_pointer str_dp = InvalidDsaPointer;
	if (!str_blob.empty())
	{
		str_dp = dsa_allocate0(state->runtime_dsa, str_blob.size());
		if (!DsaPointerIsValid(str_dp))
		{
			dsa_free(state->runtime_dsa, entries_dp);
			return false;
		}
		std::memcpy(dsa_get_address(state->runtime_dsa, str_dp), str_blob.data(), str_blob.size());
	}

	control->runtime_params_root = entries_dp;
	control->num_runtime_params = static_cast<uint32>(entries.size());
	control->runtime_param_str_root = str_dp;
	control->runtime_param_str_bytes = static_cast<uint32>(str_blob.size());
	return true;
}

bool
EvalOptimizerRuntimeExpr(QueryDesc *queryDesc,
						 const yaap::core::TypeRegistry &reg,
						 const yaap::Expression &expr,
						 yaap::core::Value &out_val)
{
	if (expr.type == yaap::ExpressionType::BOUND_SQL_VALUE)
		return EvalSqlValueFunction(
			static_cast<const yaap::BoundSqlValueExpression *>(&expr),
			reg,
			out_val);
	if (expr.type == yaap::ExpressionType::BOUND_PARAM)
		return EvalBoundParam(
			static_cast<const yaap::BoundParamExpression *>(&expr),
			queryDesc != nullptr ? queryDesc->params : nullptr,
			reg,
			out_val);
	return false;
}

yaap::core::FrozenCompiledPlan
CompileOptimizerPlanWithExternalCtes(
	QueryDesc *queryDesc,
	PgYaapQueryState *state,
	const OptimizerPlanBundle &bundle,
	const std::map<size_t, ExternalCteSpool> *external_ctes,
	std::string *out_failure_reason)
{
	if (out_failure_reason != nullptr)
		out_failure_reason->clear();
	if (queryDesc == nullptr || state == nullptr || bundle.physical_plan == nullptr || state->runtime_dsa == nullptr)
	{
		if (out_failure_reason != nullptr)
			*out_failure_reason = "missing QueryDesc, query state, physical plan, or runtime DSA";
		return yaap::core::FrozenCompiledPlan{};
	}

	const bool multi_worker = pg_yaap_parallel_max_workers > 1;
	const bool partition_probe = pg_yaap_hash_join_partition_probe;
	std::string local_reason;
	std::string *reason_sink = out_failure_reason != nullptr ? out_failure_reason : &local_reason;

	if (external_ctes == nullptr &&
	    bundle.precompiled_cache != nullptr &&
	    !bundle.precompiled_cache->cached_plan.empty() &&
	    bundle.precompiled_cache->cached_multi_worker == multi_worker &&
	    bundle.precompiled_cache->cached_partition_probe == partition_probe)
	{
		if (!BindAndPublishRuntimeParams(
				queryDesc, state, bundle.type_registry, bundle.precompiled_cache->param_specs))
		{
			if (reason_sink->empty())
				*reason_sink = "failed to evaluate or publish runtime parameters into DSA";
			return yaap::core::FrozenCompiledPlan{};
		}
		auto frozen = bundle.precompiled_cache->cached_plan.Clone();
		pipeline::AcquireCompiledPlanPartitionLocks(frozen);
		return frozen;
	}

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: optimizer plan matched direct pipeline compiler path");

	PipelineGraphBuilder builder;
	CompiledStream node;
	yaap::core::RuntimeValueResolver runtime_resolver =
		[&](const yaap::Expression &expr, yaap::core::Value &out_val) -> bool {
			return EvalOptimizerRuntimeExpr(queryDesc, bundle.type_registry, expr, out_val);
		};
	RuntimeParamCollector param_collector;
	if (bundle.precompiled_cache != nullptr)
		param_collector.specs = bundle.precompiled_cache->param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		bundle.type_registry,
		&builder,
		nullptr,
		nullptr,
		external_ctes,
		&runtime_resolver,
		&param_binder,
		bundle.precompiled_cache.get(),
		reason_sink,
		multi_worker,
		partition_probe};
	if (!CompileOptimizerNode(*bundle.physical_plan, lctx, node) || !node.valid())
	{
		lctx.Fail("root physical operator lowering produced invalid pipeline stream");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (!BindAndPublishRuntimeParams(queryDesc, state, bundle.type_registry, param_collector.specs))
	{
		lctx.Fail("failed to evaluate or publish runtime parameters into DSA");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (!AttachOutputSink(node, lctx))
	{
		lctx.Fail("failed to attach root OutputSink matching target TupleDesc");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: pipeline compiler finalized root_pid=%u cols=%zu schema=%zu",
			 node.pipeline_id, node.cols.size(), node.schema.size());
	auto frozen = builder.Finalize(node.pipeline_id);
	if (frozen.empty())
	{
		lctx.Fail("PipelineGraphBuilder::Finalize failed (cycle or incomplete pipeline graph)");
		return yaap::core::FrozenCompiledPlan{};
	}
	pipeline::AcquireCompiledPlanPartitionLocks(frozen);
	return frozen;
}

static bool
CompileOptimizerNodeImpl(const PhysicalOperator &op,
						 LoweringContext &lctx,
						 CompiledStream &out);

bool
CompileOptimizerNode(const PhysicalOperator &op,
					 LoweringContext &lctx,
					 CompiledStream &out)
{
	if (CompileOptimizerNodeImpl(op, lctx, out) && out.valid())
		return true;
	lctx.Fail(std::string("failed to lower operator ") + OptimizerOpTypeName(op));
	return false;
}

static bool
CompileOptimizerNodeImpl(const PhysicalOperator &op,
						 LoweringContext &lctx,
						 CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;
	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: CompileOptimizerNode op_type=%d outputs=%zu",
			 static_cast<int>(op.type),
			 op.outputs.size());
	switch (op.type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
			return CompileTableScanNode(static_cast<const PhysicalTableScan &>(op), lctx, out);
		case PhysicalOperatorType::DUMMY_SCAN:
			return CompileDummyScanNode(static_cast<const PhysicalDummyScan &>(op), lctx, out);
		case PhysicalOperatorType::VALUES_SCAN:
			return CompileValuesScanNode(static_cast<const PhysicalValuesScan &>(op), lctx, out);

		case PhysicalOperatorType::FILTER:
		{
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			if (filter.children.size() != 1 || filter.children[0] == nullptr)
				return false;
			CompiledStream child;
			if (!CompileOptimizerNode(*filter.children[0], lctx, child) || !child.valid())
				return false;
			return ApplyCompiledFilters(std::move(child), filter.expressions, lctx, out);
		}

		case PhysicalOperatorType::PROJECTION:
			return CompileProjectionNode(static_cast<const PhysicalProjection &>(op), lctx, out);

		case PhysicalOperatorType::HASH_GROUP_BY:
			return CompileHashAggregateNode(static_cast<const PhysicalHashAggregate &>(op), lctx, out);

		case PhysicalOperatorType::DISTINCT:
			return CompileDistinctNode(static_cast<const PhysicalDistinct &>(op), lctx, out);

		case PhysicalOperatorType::SET_OPERATION:
			return CompileSetOperationNode(static_cast<const PhysicalSetOperation &>(op), lctx, out);

		case PhysicalOperatorType::WINDOW:
			return CompileWindowNode(static_cast<const PhysicalWindow &>(op), lctx, out);

		case PhysicalOperatorType::HASH_JOIN:
			return CompileHashJoinNode(static_cast<const PhysicalHashJoin &>(op), lctx, out);

		case PhysicalOperatorType::CROSS_PRODUCT:
			return CompileCrossProductNode(static_cast<const PhysicalCrossProduct &>(op), lctx, out);

		case PhysicalOperatorType::DELIM_SCAN:
			return CompileDelimScanNode(static_cast<const PhysicalDelimScan &>(op), lctx, out);

		case PhysicalOperatorType::MATERIALIZED_CTE:
			return CompileMaterializedCteNode(static_cast<const PhysicalMaterializedCTE &>(op), lctx, out);

		case PhysicalOperatorType::RECURSIVE_CTE:
		{
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
			if (rec.children.size() != 3 || rec.children[2] == nullptr ||
				lctx.external_ctes == nullptr ||
				lctx.external_ctes->count(rec.table_index.index) == 0)
				return false;
			return CompileOptimizerNode(*rec.children[2], lctx, out);
		}

		case PhysicalOperatorType::CTE_SCAN:
			return CompileCteScanNode(static_cast<const PhysicalCTEScan &>(op), lctx, out);

		case PhysicalOperatorType::ORDER_BY:
		{
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			if (order.children.size() != 1 || order.children[0] == nullptr)
				return false;
			CompiledStream child;
			if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer order rejected: child compilation failed");
				return false;
			}
			std::vector<SortKeyDesc> sort_keys;
			if (!BuildFinalSortKeys(order, &child.outputs, child.cols, child.schema, sort_keys))
				return false;
			TupleDataLayoutSpec payload_layout;
			if (!BuildColumnOnlyLayout(child.schema, payload_layout))
				return false;
			auto &arena = lctx.builder->arena();
			const yaap::core::RelOffset payload_layout_off = PackTupleDataLayout(arena, payload_layout);
			const auto sort_keys_slice = arena.AppendSlice(sort_keys.data(), sort_keys.size());
			if (payload_layout_off.empty())
				return false;
			const uint32_t max_rows = std::max<uint32_t>(256u,
				std::min<uint32_t>(16384u,
					std::max<uint32_t>(
						child.estimated_groups,
						static_cast<uint32_t>(std::min<size_t>(order.estimated_cardinality, 16384u)))));
			pipeline::OpDescriptor desc{};
			desc.kind = pipeline::OpKind::ORDER;
			desc.body.order.sort_keys = sort_keys_slice;
			desc.body.order.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
			desc.body.order.key_layout = payload_layout_off;
			desc.body.order.payload_layout = payload_layout_off;
			desc.body.order.limit_count = 0;
			desc.body.order.limit_offset = 0;
			desc.body.order.limit_param_slot = UINT16_MAX;
			desc.body.order.offset_param_slot = UINT16_MAX;
			desc.body.order.limit_with_ties = false;
			desc.body.order.has_limit = false;
			desc.body.order.max_rows = max_rows;
			child.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, desc);
			out = std::move(child);
			return true;
		}

		case PhysicalOperatorType::LIMIT:
		{
			const auto &limit = static_cast<const PhysicalLimit &>(op);
			if (limit.children.size() != 1 || limit.children[0] == nullptr)
				return false;
			uint16_t limit_param_slot = UINT16_MAX;
			uint16_t offset_param_slot = UINT16_MAX;
			bool has_limit = false;
			uint64_t limit_count = 0;
			const auto *inner_cnt = yaap::core::UnwrapLimitCoercionExpr(limit.limit_count);
			if (inner_cnt != nullptr &&
			    inner_cnt->type == ExpressionType::BOUND_PARAM &&
			    inner_cnt->return_type.IsIntegral() &&
			    lctx.runtime_param_binder != nullptr &&
			    (*lctx.runtime_param_binder))
			{
				uint32_t slot = 0;
				yaap::core::LogicalType bound_lt{};
				if (!(*lctx.runtime_param_binder)(*inner_cnt, slot, bound_lt) || slot >= UINT16_MAX)
					return false;
				limit_param_slot = static_cast<uint16_t>(slot);
				has_limit = true;
				limit_count = 0;
			}
			else if (!TryParseLimitCountSpec(limit.limit_count, has_limit, limit_count, lctx.runtime_resolver))
			{
				return false;
			}
			uint64_t limit_offset = 0;
			const auto *inner_off = yaap::core::UnwrapLimitCoercionExpr(limit.limit_offset);
			if (inner_off != nullptr &&
			    inner_off->type == ExpressionType::BOUND_PARAM &&
			    inner_off->return_type.IsIntegral() &&
			    lctx.runtime_param_binder != nullptr &&
			    (*lctx.runtime_param_binder))
			{
				uint32_t slot = 0;
				yaap::core::LogicalType bound_lt{};
				if (!(*lctx.runtime_param_binder)(*inner_off, slot, bound_lt) || slot >= UINT16_MAX)
					return false;
				offset_param_slot = static_cast<uint16_t>(slot);
				limit_offset = 0;
			}
			else if (!TryParseLimitOffsetSpec(limit.limit_offset, limit_offset, lctx.runtime_resolver))
			{
				return false;
			}
			const bool has_runtime_param =
				(limit_param_slot != UINT16_MAX || offset_param_slot != UINT16_MAX);

			if (IsTopNNode(op))
			{
				const auto &order = static_cast<const PhysicalOrderBy &>(*limit.children[0]);
				if (!has_runtime_param && has_limit && limit_count == 0)
				{
					CompiledStream child;
					if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
						return false;
					pipeline::OpDescriptor desc{};
					desc.kind = pipeline::OpKind::LIMIT;
					desc.body.limit.limit_count = 0;
					desc.body.limit.limit_offset = limit_offset;
					desc.body.limit.limit_param_slot = UINT16_MAX;
					desc.body.limit.offset_param_slot = UINT16_MAX;
					desc.body.limit.has_limit = true;
					lctx.builder->AppendMidOp(child.pipeline_id, desc, true);
					out = std::move(child);
					return true;
				}
				auto &arena = lctx.builder->arena();
				const uint64_t keep_rows_u64 = has_limit
					? ((limit_offset <= UINT64_MAX - limit_count)
						? (limit_count + limit_offset)
						: UINT64_MAX)
					: UINT64_MAX;

				auto expr_is_deterministic_for_late_topn = [](const Expression *root) -> bool {
					auto rec = [](auto &self, const Expression *e) -> bool {
						if (e == nullptr)
							return false;
						switch (e->type)
						{
							case ExpressionType::BOUND_COLUMN_REF:
							case ExpressionType::BOUND_CONSTANT:
							case ExpressionType::BOUND_SQL_VALUE:
							case ExpressionType::BOUND_PARAM:
								return true;
							case ExpressionType::BOUND_FUNCTION:
							{
								const auto *fn = static_cast<const BoundFunctionExpression *>(e);
								if (fn->winref != 0 || fn->filter_expr != nullptr ||
								    !fn->bound_fn.properties.deterministic)
									return false;
								for (const auto &ch : fn->children)
								{
									if (!self(self, ch.get()))
										return false;
								}
								return true;
							}
							case ExpressionType::BOUND_CAST:
							{
								const auto *cs = static_cast<const BoundCastExpression *>(e);
								if (!cs->bound_fn.properties.deterministic)
									return false;
								return self(self, cs->child.get());
							}
							case ExpressionType::BOUND_CONJUNCTION:
							{
								const auto *cj = static_cast<const BoundConjunctionExpression *>(e);
								for (const auto &ch : cj->children)
								{
									if (!self(self, ch.get()))
										return false;
								}
								return true;
							}
							case ExpressionType::BOUND_CASE:
							{
								const auto *ce = static_cast<const BoundCaseExpression *>(e);
								for (const auto &ck : ce->case_checks)
								{
									if (!self(self, ck.when_expr.get()) ||
									    !self(self, ck.then_expr.get()))
										return false;
								}
								return ce->else_expr == nullptr || self(self, ce->else_expr.get());
							}
							default:
								return false;
						}
					};
					return rec(rec, root);
				};

				auto collect_expr_col_refs = [](const Expression *root,
				                                std::vector<const BoundColumnRefExpression *> &refs) {
					auto rec = [&](auto &self, const Expression *e) -> void {
						if (e == nullptr)
							return;
						switch (e->type)
						{
							case ExpressionType::BOUND_COLUMN_REF:
								refs.push_back(static_cast<const BoundColumnRefExpression *>(e));
								return;
							case ExpressionType::BOUND_FUNCTION:
							{
								const auto *fn = static_cast<const BoundFunctionExpression *>(e);
								for (const auto &ch : fn->children)
									self(self, ch.get());
								return;
							}
							case ExpressionType::BOUND_CAST:
								self(self, static_cast<const BoundCastExpression *>(e)->child.get());
								return;
							case ExpressionType::BOUND_CONJUNCTION:
							{
								const auto *cj = static_cast<const BoundConjunctionExpression *>(e);
								for (const auto &ch : cj->children)
									self(self, ch.get());
								return;
							}
							case ExpressionType::BOUND_CASE:
							{
								const auto *ce = static_cast<const BoundCaseExpression *>(e);
								for (const auto &ck : ce->case_checks)
								{
									self(self, ck.when_expr.get());
									self(self, ck.then_expr.get());
								}
								self(self, ce->else_expr.get());
								return;
							}
							default:
								return;
						}
					};
					rec(rec, root);
				};

				const PhysicalProjection *opt_proj =
					(order.children[0] != nullptr &&
					 order.children[0]->type == PhysicalOperatorType::PROJECTION)
						? static_cast<const PhysicalProjection *>(order.children[0].get())
						: nullptr;
				bool peel_opt_proj = false;
				if (!has_runtime_param && has_limit && limit_count > 0 &&
				    keep_rows_u64 <= 4096 && opt_proj != nullptr &&
				    opt_proj->children.size() == 1 && opt_proj->children[0] != nullptr &&
				    opt_proj->select_list.size() == opt_proj->outputs.size() &&
				    !opt_proj->select_list.empty())
				{
					const PhysicalOperator *cur = opt_proj->children[0].get();
					while (cur != nullptr &&
					       cur->type == PhysicalOperatorType::FILTER &&
					       cur->children.size() == 1)
						cur = cur->children[0].get();
					if (cur != nullptr && cur->type == PhysicalOperatorType::TABLE_SCAN)
					{
						peel_opt_proj = true;
						for (const Expression *pe : opt_proj->select_list)
						{
							if (!expr_is_deterministic_for_late_topn(pe))
							{
								peel_opt_proj = false;
								break;
							}
						}
					}
				}

				CompiledStream child;
				if (peel_opt_proj)
				{
					if (!CompileOptimizerNode(*opt_proj->children[0], lctx, child) || !child.valid())
						return false;
				}
				else
				{
					if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
						return false;
				}

				std::vector<SortKeyDesc> sort_keys;
				if (!peel_opt_proj)
				{
					if (!BuildFinalSortKeys(order,
							&child.outputs,
							child.cols,
							child.schema,
							sort_keys))
						return false;
				}

				/* Cross-pipeline Top-N Late Materialization
				 * (`SeqScan -> [Filter] -> [SortExprProj] -> TopN -> HeapFetch -> [PostProj]`):
				 * When a bounded Top-N (`keep_rows <= 4096`) sits over a single Heap
				 * `SEQ_SCAN` (with optional `FILTER` mid-ops and an optional deterministic
				 * `PhysicalProjection`) and projects varlena/wide payload columns not
				 * referenced by any filter or sort key, have `SEQ_SCAN` emit only the
				 * eager columns + a packed 64-bit `HeapRowRef` into `TOP_N`, batch-fetch
				 * deferred columns via `HEAP_FETCH` after `TOP_N`, and evaluate any
				 * remaining targetlist expressions strictly on the final Top-N survivors. */
				bool use_late_heap_fetch = false;
				uint16_t late_rowref_slot = 0;
				std::vector<ColumnSchema> late_eager_schema;
				std::vector<ColumnSchema> late_topn_schema;
				std::vector<ColumnSchema> late_deferred_schema;
				std::vector<SortKeyDesc> late_topn_sort_keys;
				bool has_pre_sort_proj = false;
				yaap::core::ExprProgram pre_sort_prog;
				if (!has_runtime_param && has_limit && limit_count > 0 &&
				    keep_rows_u64 <= 4096 && !child.schema.empty() && !order.orders.empty() &&
				    lctx.builder->MetaPipelineMembers(child.pipeline_id).size() == 1)
				{
					DraftPipeline &cand_pipe = lctx.builder->Pipeline(child.pipeline_id);
					bool pipe_eligible = cand_pipe.has_source &&
						cand_pipe.source.kind == pipeline::OpKind::SEQ_SCAN &&
						cand_pipe.source.body.seq_scan.n_partitions <= 65534u &&
						child.cols.size() == child.schema.size();
					if (pipe_eligible)
					{
						for (const pipeline::OpDescriptor &mid : cand_pipe.ops)
						{
							if (mid.kind != pipeline::OpKind::FILTER)
							{
								pipe_eligible = false;
								break;
							}
						}
					}
					if (pipe_eligible)
					{
						std::vector<uint8_t> slot_needed_early(kDataChunkMaxSlots, 0);
						const void *arena_base = arena.MutableHeader<pipeline::CompiledPlanHeader>();
						const uint32_t arena_bytes = static_cast<uint32_t>(arena.CurrentBytes());
						for (const pipeline::OpDescriptor &mid : cand_pipe.ops)
						{
							const auto fprog = yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
								arena_base, arena_bytes, mid.body.filter.program);
							const auto steps = fprog.StepsView();
							const auto extra_args = fprog.ExtraArgsView();
							for (const auto &st : steps)
							{
								const uint8_t n_in = std::min<uint8_t>(st.n_args, yaap::core::kExprStepInlineArgs);
								for (uint8_t k = 0; k < n_in; ++k)
								{
									const uint16_t s = st.inline_args[k].slot;
									if (!yaap::core::IsExprScratchSlot(s) && s < kDataChunkMaxSlots)
										slot_needed_early[s] = 1;
								}
								for (uint8_t k = yaap::core::kExprStepInlineArgs; k < st.n_args; ++k)
								{
									const size_t ea_idx = static_cast<size_t>(st.extra_args_offset) +
										(k - yaap::core::kExprStepInlineArgs);
									if (ea_idx < extra_args.size())
									{
										const uint16_t s = extra_args[ea_idx].slot;
										if (!yaap::core::IsExprScratchSlot(s) && s < kDataChunkMaxSlots)
											slot_needed_early[s] = 1;
									}
								}
							}
							for (const auto &ed : fprog.ExprsView())
							{
								if (ed.n_steps == 0 &&
								    !yaap::core::IsExprScratchSlot(ed.output_slot) &&
								    ed.output_slot < kDataChunkMaxSlots)
									slot_needed_early[ed.output_slot] = 1;
							}
						}

						auto lookup_scan_col_idx = [&](const BoundColumnRefExpression *cr) -> int32_t {
							ColumnRef ref{};
							const ColumnSchema *col = nullptr;
							if (!LookupNamedExprInputColumn(
									cr, &child.outputs, child.cols, child.schema, ref, col) ||
							    col == nullptr)
								return -1;
							for (size_t ci = 0; ci < child.cols.size(); ++ci)
							{
								if (child.cols[ci] == ref)
									return static_cast<int32_t>(ci);
							}
							return -1;
						};

						std::vector<uint8_t> col_needed_early(child.schema.size(), 0);
						std::vector<uint8_t> col_needed_by_output(child.schema.size(), peel_opt_proj ? 0 : 1);

						struct ResolvedOrderItem {
							bool                  is_direct_scan_col = false;
							uint16_t              scan_col_idx = UINT16_MAX;
							uint16_t              pre_sort_idx = UINT16_MAX;
							bool                  asc = true;
							bool                  nulls_first = false;
							Oid                   sort_coll = InvalidOid;
						};
						std::vector<ResolvedOrderItem> resolved_orders;
						std::vector<ColumnSchema> pre_sort_schemas;
						uint16_t next_slot = NextFreeSlot(child.schema);

						if (!peel_opt_proj)
						{
							for (const SortKeyDesc &sk : sort_keys)
							{
								if (sk.col_idx >= child.schema.size())
								{
									pipe_eligible = false;
									break;
								}
								col_needed_early[sk.col_idx] = 1;
								if (child.schema[sk.col_idx].chunk_slot < kDataChunkMaxSlots)
									slot_needed_early[child.schema[sk.col_idx].chunk_slot] = 1;
								ResolvedOrderItem roi{};
								roi.is_direct_scan_col = true;
								roi.scan_col_idx = sk.col_idx;
								roi.asc = sk.asc;
								roi.nulls_first = sk.nulls_first;
								roi.sort_coll = sk.collation_oid;
								resolved_orders.push_back(roi);
							}
						}
						else
						{
							for (Expression *pe : opt_proj->select_list)
							{
								std::vector<const BoundColumnRefExpression *> refs;
								collect_expr_col_refs(pe, refs);
								for (const auto *cr : refs)
								{
									const int32_t cidx = lookup_scan_col_idx(cr);
									if (cidx < 0)
									{
										pipe_eligible = false;
										break;
									}
									col_needed_by_output[static_cast<size_t>(cidx)] = 1;
								}
								if (!pipe_eligible)
									break;
							}

							for (size_t oi = 0; pipe_eligible && oi < order.orders.size(); ++oi)
							{
								const auto *ord_ref =
									dynamic_cast<const BoundColumnRefExpression *>(order.orders[oi]);
								if (ord_ref == nullptr)
								{
									pipe_eligible = false;
									break;
								}
								Expression *src_expr = nullptr;
								for (size_t pi = 0; pi < opt_proj->outputs.size(); ++pi)
								{
									if (opt_proj->outputs[pi].binding == ord_ref->binding)
									{
										src_expr = opt_proj->select_list[pi];
										break;
									}
								}
								const bool asc = (oi < order.ascending.size()) ? order.ascending[oi] : true;
								const bool nf = (oi < order.nulls_first.size()) ? order.nulls_first[oi] : false;

								if (src_expr == nullptr)
								{
									const int32_t direct_idx = lookup_scan_col_idx(ord_ref);
									if (direct_idx < 0)
									{
										pipe_eligible = false;
										break;
									}
									const uint16_t sc_idx = static_cast<uint16_t>(direct_idx);
									col_needed_early[sc_idx] = 1;
									if (child.schema[sc_idx].chunk_slot < kDataChunkMaxSlots)
										slot_needed_early[child.schema[sc_idx].chunk_slot] = 1;
									ResolvedOrderItem roi{};
									roi.is_direct_scan_col = true;
									roi.scan_col_idx = sc_idx;
									roi.asc = asc;
									roi.nulls_first = nf;
									roi.sort_coll = NormalizeSortCollationOid(
										ord_ref->return_type, child.schema[sc_idx].logical_type);
									resolved_orders.push_back(roi);
									continue;
								}

								if (const auto *direct_cr =
								        dynamic_cast<const BoundColumnRefExpression *>(src_expr))
								{
									const int32_t cidx = lookup_scan_col_idx(direct_cr);
									if (cidx < 0)
									{
										pipe_eligible = false;
										break;
									}
									const uint16_t sc_idx = static_cast<uint16_t>(cidx);
									col_needed_early[sc_idx] = 1;
									if (child.schema[sc_idx].chunk_slot < kDataChunkMaxSlots)
										slot_needed_early[child.schema[sc_idx].chunk_slot] = 1;
									ResolvedOrderItem roi{};
									roi.is_direct_scan_col = true;
									roi.scan_col_idx = sc_idx;
									roi.asc = asc;
									roi.nulls_first = nf;
									roi.sort_coll = NormalizeSortCollationOid(
										ord_ref->return_type, child.schema[sc_idx].logical_type);
									resolved_orders.push_back(roi);
								}
								else
								{
									std::vector<const BoundColumnRefExpression *> refs;
									collect_expr_col_refs(src_expr, refs);
									for (const auto *cr : refs)
									{
										const int32_t cidx = lookup_scan_col_idx(cr);
										if (cidx < 0)
										{
											pipe_eligible = false;
											break;
										}
										const uint16_t sc_idx = static_cast<uint16_t>(cidx);
										col_needed_early[sc_idx] = 1;
										if (child.schema[sc_idx].chunk_slot < kDataChunkMaxSlots)
											slot_needed_early[child.schema[sc_idx].chunk_slot] = 1;
									}
									if (!pipe_eligible)
										break;

									ExprCompileResult comp_res{};
									ColumnSchema mapped{};
									if (!CompileOptimizerExpr(
											src_expr, pre_sort_prog, next_slot,
											&child.outputs, child.cols, child.schema, nullptr,
											comp_res, true,
											lctx.runtime_resolver, lctx.runtime_param_binder) ||
									    !MapProjectedExprSchema(
											comp_res.type, lctx.type_registry, comp_res.slot, mapped))
									{
										pipe_eligible = false;
										break;
									}
									mapped.src_attno = 0;
									const uint16_t ps_idx = static_cast<uint16_t>(pre_sort_schemas.size());
									pre_sort_schemas.push_back(mapped);
									has_pre_sort_proj = true;

									ResolvedOrderItem roi{};
									roi.is_direct_scan_col = false;
									roi.pre_sort_idx = ps_idx;
									roi.asc = asc;
									roi.nulls_first = nf;
									roi.sort_coll = NormalizeSortCollationOid(
										ord_ref->return_type, mapped.logical_type);
									resolved_orders.push_back(roi);
								}
							}
						}

						uint32_t deferred_bytes = 0;
						bool has_deferred_varlena = false;
						std::vector<uint16_t> orig_to_narrow(child.schema.size(), UINT16_MAX);
						if (pipe_eligible)
						{
							for (size_t i = 0; i < child.schema.size(); ++i)
							{
								const ColumnSchema &cs = child.schema[i];
								if (cs.chunk_slot >= kDataChunkMaxSlots || cs.src_attno <= 0)
								{
									pipe_eligible = false;
									break;
								}
								if (slot_needed_early[cs.chunk_slot] != 0)
									col_needed_early[i] = 1;
								if (col_needed_early[i] != 0)
								{
									orig_to_narrow[i] = static_cast<uint16_t>(late_eager_schema.size());
									late_eager_schema.push_back(cs);
								}
								else if (col_needed_by_output[i] != 0)
								{
									late_deferred_schema.push_back(cs);
									if (cs.storage_phys == yaap::core::PhysicalType::STRING ||
									    pg_yaap::pipeline::ColumnSchemaIsDecimal(cs))
									{
										has_deferred_varlena = true;
										deferred_bytes += 24u;
									}
									else
									{
										deferred_bytes += static_cast<uint32_t>(std::max<int16_t>(1, cs.typlen));
									}
								}
							}
						}

						if (pipe_eligible && !late_deferred_schema.empty() &&
						    (has_deferred_varlena || deferred_bytes >= 16u))
						{
							uint16_t rr_slot = next_slot;
							if (rr_slot >= kDataChunkMaxSlots)
								rr_slot = late_deferred_schema[0].chunk_slot;
							ColumnSchema rr_cs{};
							if (rr_slot < kDataChunkMaxSlots &&
							    MapProjectedExprSchema(yaap::core::LogicalType::Bigint(),
							                           lctx.type_registry,
							                           rr_slot,
							                           rr_cs))
							{
								rr_cs.src_attno = 0;
								late_rowref_slot = rr_slot;
								late_topn_schema = late_eager_schema;
								const uint16_t pre_sort_base =
									static_cast<uint16_t>(late_topn_schema.size());
								for (const ColumnSchema &ps : pre_sort_schemas)
									late_topn_schema.push_back(ps);
								late_topn_schema.push_back(rr_cs);

								late_topn_sort_keys.clear();
								bool keys_ok = true;
								for (const ResolvedOrderItem &roi : resolved_orders)
								{
									uint16_t target_idx = UINT16_MAX;
									if (roi.is_direct_scan_col)
									{
										if (roi.scan_col_idx >= orig_to_narrow.size() ||
										    orig_to_narrow[roi.scan_col_idx] == UINT16_MAX)
										{
											keys_ok = false;
											break;
										}
										target_idx = orig_to_narrow[roi.scan_col_idx];
									}
									else
									{
										target_idx = static_cast<uint16_t>(pre_sort_base + roi.pre_sort_idx);
									}
									late_topn_sort_keys.push_back(
										SortKeyDesc{roi.sort_coll, target_idx, roi.asc, roi.nulls_first, 0});
								}
								use_late_heap_fetch = keys_ok;
							}
						}
					}
				}

				if (!use_late_heap_fetch && peel_opt_proj)
				{
					CompiledStream proj_stream;
					if (!CompileProjectionFromStream(*opt_proj, lctx, child, proj_stream, 0) ||
					    !proj_stream.valid())
						return false;
					child = std::move(proj_stream);
					if (!BuildFinalSortKeys(order,
							&child.outputs,
							child.cols,
							child.schema,
							sort_keys))
						return false;
				}

				const std::vector<ColumnSchema> &effective_topn_schema =
					use_late_heap_fetch ? late_topn_schema : child.schema;
				const std::vector<SortKeyDesc> &effective_sort_keys =
					use_late_heap_fetch ? late_topn_sort_keys : sort_keys;

				TupleDataLayoutSpec payload_layout;
				if (!BuildColumnOnlyLayout(effective_topn_schema, payload_layout))
					return false;
				const yaap::core::RelOffset payload_layout_off = PackTupleDataLayout(arena, payload_layout);
				const auto sort_keys_slice = arena.AppendSlice(
					effective_sort_keys.data(), effective_sort_keys.size());
				if (payload_layout_off.empty())
					return false;
				const uint64_t topn_fixed_bytes = (keep_rows_u64 <= 65536)
					? (keep_rows_u64 * static_cast<uint64_t>(std::max<uint32_t>(1u, payload_layout.row_width)))
					: UINT64_MAX;
				if (!has_runtime_param && has_limit && limit_count > 0 &&
				    keep_rows_u64 <= 65536 && topn_fixed_bytes <= (8ULL * 1024ULL * 1024ULL))
				{
					const uint32_t keep_rows = static_cast<uint32_t>(keep_rows_u64);
					const yaap::core::RelOffset input_schema_off =
						PackSchemaDescriptor(arena, effective_topn_schema);
					if (input_schema_off.empty())
						return false;

					if (use_late_heap_fetch)
					{
						const yaap::core::RelOffset eager_schema_off =
							PackSchemaDescriptor(arena, late_eager_schema);
						const yaap::core::RelOffset fetch_schema_off =
							PackSchemaDescriptor(arena, late_deferred_schema);
						if (eager_schema_off.empty() || fetch_schema_off.empty())
							return false;

						DraftPipeline &scan_pipe = lctx.builder->Pipeline(child.pipeline_id);
						scan_pipe.source.body.seq_scan.output_schema = eager_schema_off;
						scan_pipe.source.body.seq_scan.emit_rowref = 1;
						scan_pipe.source.body.seq_scan.rowref_chunk_slot = late_rowref_slot;

						if (has_pre_sort_proj)
						{
							pipeline::OpDescriptor pre_proj_desc{};
							pre_proj_desc.kind = pipeline::OpKind::PROJECTION;
							pre_proj_desc.body.project.program = arena.PackExprProgram(pre_sort_prog);
							lctx.builder->AppendMidOp(child.pipeline_id, pre_proj_desc, false);
						}

						pipeline::OpDescriptor desc{};
						desc.kind = pipeline::OpKind::TOP_N;
						desc.body.top_n.input_schema = input_schema_off;
						desc.body.top_n.layout = payload_layout_off;
						desc.body.top_n.sort_keys = sort_keys_slice;
						desc.body.top_n.n_sort_keys = static_cast<uint16_t>(effective_sort_keys.size());
						desc.body.top_n.with_ties = limit.with_ties ? 1 : 0;
						desc.body.top_n.max_rows = keep_rows;
						desc.body.top_n.offset_rows = static_cast<uint32_t>(limit_offset);
						const uint32_t producer_pid = child.pipeline_id;
						child.pipeline_id = lctx.builder->EmitPipelineBreaker(producer_pid, desc);

						const DraftPipeline &src_scan_pipe = lctx.builder->Pipeline(producer_pid);
						pipeline::OpDescriptor fetch_desc{};
						fetch_desc.kind = pipeline::OpKind::HEAP_FETCH;
						fetch_desc.body.heap_fetch.relid = src_scan_pipe.source.body.seq_scan.relid;
						fetch_desc.body.heap_fetch.n_partitions = src_scan_pipe.source.body.seq_scan.n_partitions;
						fetch_desc.body.heap_fetch.fetch_schema = fetch_schema_off;
						fetch_desc.body.heap_fetch.partitions = src_scan_pipe.source.body.seq_scan.partitions;
						fetch_desc.body.heap_fetch.rowref_chunk_slot = late_rowref_slot;
						fetch_desc.body.heap_fetch.is_partitioned = src_scan_pipe.source.body.seq_scan.is_partitioned;
						lctx.builder->AppendMidOp(child.pipeline_id, fetch_desc, false);

						/* Attach same-pipeline TopN dynamic cutoff filter to SEQ_SCAN as well. */
						if (!effective_sort_keys.empty() &&
						    effective_sort_keys[0].col_idx < late_topn_schema.size())
						{
							const ColumnSchema &lead_col = late_topn_schema[effective_sort_keys[0].col_idx];
							const auto lead_bank = yaap::core::CanonicalBankType(lead_col.storage_phys);
							const bool lead_supported =
								!pg_yaap::pipeline::ColumnSchemaIsDecimal(lead_col) &&
								!pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(lead_col) &&
								(lead_bank == yaap::core::PhysicalType::INT8 ||
								 lead_bank == yaap::core::PhysicalType::INT16 ||
								 lead_bank == yaap::core::PhysicalType::INT32 ||
								 lead_bank == yaap::core::PhysicalType::UINT32 ||
								 lead_bank == yaap::core::PhysicalType::INT64 ||
								 lead_bank == yaap::core::PhysicalType::FLOAT32 ||
								 lead_bank == yaap::core::PhysicalType::FLOAT64);
							DraftPipeline &src_pipe = lctx.builder->Pipeline(producer_pid);
							if (lead_supported && lead_col.src_attno > 0 &&
							    src_pipe.sink.shared_channel_id != pipeline::kInvalidRuntimeId)
							{
								auto &tf = src_pipe.source.body.seq_scan.topn_filter;
								tf.topn_channel_id = src_pipe.sink.shared_channel_id;
								tf.attno = static_cast<uint16_t>(lead_col.src_attno);
								tf.storage_phys = lead_bank;
								tf.asc = effective_sort_keys[0].asc ? 1 : 0;
								tf.nulls_first = effective_sort_keys[0].nulls_first ? 1 : 0;
								tf.has_null = (payload_layout.validity_width > 0) ? 1 : 0;
								tf.enabled = 1;
								tf.is_hash_agg_channel = 0;
							}
						}

						if (peel_opt_proj)
						{
							CompiledStream proj_out;
							if (!CompileProjectionFromStream(
									*opt_proj, lctx, child, proj_out,
									static_cast<uint16_t>(late_rowref_slot + 1u)) ||
							    !proj_out.valid())
								return false;
							out = std::move(proj_out);
						}
						else
						{
							out = std::move(child);
						}
						return true;
					}

					pipeline::OpDescriptor desc{};
					desc.kind = pipeline::OpKind::TOP_N;
					desc.body.top_n.input_schema = input_schema_off;
					desc.body.top_n.layout = payload_layout_off;
					desc.body.top_n.sort_keys = sort_keys_slice;
					desc.body.top_n.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
					desc.body.top_n.with_ties = limit.with_ties ? 1 : 0;
					desc.body.top_n.max_rows = keep_rows;
					desc.body.top_n.offset_rows = static_cast<uint32_t>(limit_offset);
					const uint32_t producer_pid = child.pipeline_id;
					child.pipeline_id = lctx.builder->EmitPipelineBreaker(producer_pid, desc);

					/* Push Top-N dynamic cutoff filter down to same-pipeline SEQ_SCAN
					 * whenever the leading sort key maps cleanly to a fixed-width
					 * non-decimal scan column. */
					if (!sort_keys.empty() && sort_keys[0].col_idx < child.cols.size() &&
					    sort_keys[0].col_idx < child.schema.size())
					{
						const ColumnSchema &lead_col = child.schema[sort_keys[0].col_idx];
						const auto lead_bank = yaap::core::CanonicalBankType(lead_col.storage_phys);
						const bool lead_supported =
							!pg_yaap::pipeline::ColumnSchemaIsDecimal(lead_col) &&
							!pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(lead_col) &&
							(lead_bank == yaap::core::PhysicalType::INT8 ||
							 lead_bank == yaap::core::PhysicalType::INT16 ||
							 lead_bank == yaap::core::PhysicalType::INT32 ||
							 lead_bank == yaap::core::PhysicalType::UINT32 ||
							 lead_bank == yaap::core::PhysicalType::INT64 ||
							 lead_bank == yaap::core::PhysicalType::FLOAT32 ||
							 lead_bank == yaap::core::PhysicalType::FLOAT64);

						DraftPipeline &src_pipe = lctx.builder->Pipeline(producer_pid);
						bool src_pipe_safe = lead_supported &&
							src_pipe.has_source &&
							src_pipe.source.kind == pipeline::OpKind::SEQ_SCAN &&
							src_pipe.has_sink &&
							src_pipe.sink.kind == pipeline::OpKind::TOP_N &&
							src_pipe.sink.shared_channel_id != pipeline::kInvalidRuntimeId;
						if (src_pipe_safe)
						{
							for (const pipeline::OpDescriptor &mid : src_pipe.ops)
							{
								if (mid.kind == pipeline::OpKind::FILTER ||
								    mid.kind == pipeline::OpKind::PROJECTION)
									continue;
								if ((mid.kind == pipeline::OpKind::HASH_JOIN ||
								     mid.kind == pipeline::OpKind::HASH_JOIN_PROBE) &&
								    (mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
								     mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI))
									continue;
								src_pipe_safe = false;
								break;
							}
						}
						if (src_pipe_safe)
						{
							const PhysicalOperator *opt_cur = order.children[0].get();
							ColumnRef key_ref = child.cols[sort_keys[0].col_idx];
							while (opt_cur != nullptr)
							{
								if (opt_cur->type == PhysicalOperatorType::TABLE_SCAN)
								{
									const auto *opt_scan = static_cast<const PhysicalTableScan *>(opt_cur);
									if (src_pipe.source.body.seq_scan.relid == opt_scan->relid &&
									    key_ref.table_index == opt_scan->table_index &&
									    key_ref.IsValid())
									{
										auto &tf = src_pipe.source.body.seq_scan.topn_filter;
										tf.topn_channel_id = src_pipe.sink.shared_channel_id;
										tf.attno = static_cast<uint16_t>(key_ref.column_index.index + 1);
										tf.storage_phys = lead_bank;
										tf.asc = sort_keys[0].asc ? 1 : 0;
										tf.nulls_first = sort_keys[0].nulls_first ? 1 : 0;
										tf.has_null = (payload_layout.validity_width > 0) ? 1 : 0;
										tf.enabled = 1;
										if (pg_yaap_trace_hooks)
											elog(LOG,
											     "pg_yaap: attached TopN dynamic filter relid=%u attno=%u bank=%u asc=%u nf=%u ch=%u",
											     opt_scan->relid,
											     static_cast<unsigned>(tf.attno),
											     static_cast<unsigned>(tf.storage_phys),
											     static_cast<unsigned>(tf.asc),
											     static_cast<unsigned>(tf.nulls_first),
											     tf.topn_channel_id);
									}
									break;
								}
								if (opt_cur->type == PhysicalOperatorType::FILTER &&
								    opt_cur->children.size() == 1)
								{
									opt_cur = opt_cur->children[0].get();
									continue;
								}
								if (opt_cur->type == PhysicalOperatorType::PROJECTION &&
								    opt_cur->children.size() == 1)
								{
									const auto *opt_proj = static_cast<const PhysicalProjection *>(opt_cur);
									bool remapped = false;
									for (size_t pi = 0; pi < opt_proj->outputs.size() && pi < opt_proj->select_list.size(); ++pi)
									{
										if (opt_proj->outputs[pi].binding == key_ref)
										{
											const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(opt_proj->select_list[pi]);
											if (cr == nullptr)
												break;
											key_ref = cr->binding;
											remapped = true;
											break;
										}
									}
									if (key_ref.table_index == opt_proj->table_index && !remapped)
										break;
									opt_cur = opt_cur->children[0].get();
									continue;
								}
								if (opt_cur->type == PhysicalOperatorType::HASH_JOIN &&
								    opt_cur->children.size() == 2)
								{
									const auto *inner_opt_join = static_cast<const PhysicalHashJoin *>(opt_cur);
									if (inner_opt_join->join_type != yaap::JOIN_INNER &&
									    inner_opt_join->join_type != yaap::JOIN_SEMI)
										break;
									opt_cur = inner_opt_join->build_left
										? inner_opt_join->children[1].get()
										: inner_opt_join->children[0].get();
									continue;
								}
								break;
							}
						}

						/* Push bounded group-key Top-N prefix pruning (`GROUP BY k ORDER BY k LIMIT N`)
						 * into `HASH_AGGREGATE` (and upstream `SEQ_SCAN`) whenever no `FILTER` (`HAVING`)
						 * sits between `HASH_AGGREGATE` and `TOP_N` and the leading sort key is one of
						 * `HASH_AGGREGATE`'s fixed-width non-decimal group columns. */
						bool agg_pipe_safe = lead_supported &&
							!limit.with_ties &&
							keep_rows <= 4096u &&
							src_pipe.has_source &&
							src_pipe.source.kind == pipeline::OpKind::HASH_AGGREGATE &&
							src_pipe.source.shared_channel_id != pipeline::kInvalidRuntimeId;
						if (agg_pipe_safe)
						{
							for (const pipeline::OpDescriptor &mid : src_pipe.ops)
							{
								if (mid.kind != pipeline::OpKind::PROJECTION)
								{
									agg_pipe_safe = false;
									break;
								}
							}
						}
						if (agg_pipe_safe)
						{
							const PhysicalOperator *opt_cur = order.children[0].get();
							ColumnRef key_ref = child.cols[sort_keys[0].col_idx];
							while (opt_cur != nullptr &&
							       opt_cur->type == PhysicalOperatorType::PROJECTION &&
							       opt_cur->children.size() == 1)
							{
								const auto *opt_proj = static_cast<const PhysicalProjection *>(opt_cur);
								bool remapped = false;
								for (size_t pi = 0; pi < opt_proj->outputs.size() && pi < opt_proj->select_list.size(); ++pi)
								{
									if (opt_proj->outputs[pi].binding == key_ref)
									{
										const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(opt_proj->select_list[pi]);
										if (cr == nullptr)
											break;
										key_ref = cr->binding;
										remapped = true;
										break;
									}
								}
								if (key_ref.table_index == opt_proj->table_index && !remapped)
								{
									opt_cur = nullptr;
									break;
								}
								opt_cur = opt_cur->children[0].get();
							}

							if (opt_cur != nullptr &&
							    opt_cur->type == PhysicalOperatorType::HASH_GROUP_BY)
							{
								const auto *opt_agg = static_cast<const PhysicalHashAggregate *>(opt_cur);
								if (key_ref.table_index == opt_agg->group_index &&
								    key_ref.column_index.index < opt_agg->groups.size())
								{
									const uint16_t group_col_idx =
										static_cast<uint16_t>(key_ref.column_index.index);
									const void *arena_base = arena.MutableHeader<pipeline::CompiledPlanHeader>();
									const uint32_t arena_bytes = static_cast<uint32_t>(arena.CurrentBytes());
									const auto *agg_layout = pipeline::ResolveArenaLayout(
										arena_base, arena_bytes, src_pipe.source.body.hash_agg.layout);
									bool layout_ok = agg_layout != nullptr &&
										group_col_idx < agg_layout->column_count;
									if (layout_ok)
									{
										const auto *aggs = agg_layout->aggregates();
										for (uint16_t a = 0; a < agg_layout->aggregate_count; ++a)
										{
											if (aggs[a].kind == pg_yaap::pipeline::TdcAggKind::COUNT_DISTINCT_NONNULL ||
											    (aggs[a].agg_flags & pg_yaap::pipeline::kTdcAggFlagDistinct) != 0)
											{
												layout_ok = false;
												break;
											}
										}
									}
									if (layout_ok)
									{
										pipeline::HashAggTopNFilterSpec agg_tf{};
										agg_tf.keep_rows = keep_rows;
										agg_tf.group_col_idx = group_col_idx;
										agg_tf.storage_phys = lead_bank;
										agg_tf.asc = sort_keys[0].asc ? 1 : 0;
										agg_tf.nulls_first = sort_keys[0].nulls_first ? 1 : 0;
										agg_tf.has_null = (agg_layout->validity_width > 0) ? 1 : 0;
										agg_tf.enabled = 1;

										src_pipe.source.body.hash_agg.topn_filter = agg_tf;
										const auto agg_ch_id = src_pipe.source.shared_channel_id;
										const auto *grp_col_expr = dynamic_cast<const BoundColumnRefExpression *>(
											opt_agg->groups[group_col_idx]);

										for (uint32_t pid = 0; pid < lctx.builder->NumPipelines(); ++pid)
										{
											DraftPipeline &prod_pipe = lctx.builder->Pipeline(pid);
											if (!prod_pipe.has_sink ||
											    prod_pipe.sink.kind != pipeline::OpKind::HASH_AGGREGATE ||
											    prod_pipe.sink.shared_channel_id != agg_ch_id)
												continue;
											prod_pipe.sink.body.hash_agg.topn_filter = agg_tf;

											/* Also push the HashAgg's monotonic distinct group bound down into
											 * upstream SEQ_SCAN when the group column is a direct scan column. */
											if (grp_col_expr == nullptr ||
											    !opt_agg->pre_projections.empty() ||
											    opt_agg->children.size() != 1 ||
											    !prod_pipe.has_source ||
											    prod_pipe.source.kind != pipeline::OpKind::SEQ_SCAN ||
											    prod_pipe.source.body.seq_scan.topn_filter.enabled != 0)
												continue;

											bool scan_ops_safe = true;
											for (const pipeline::OpDescriptor &pmid : prod_pipe.ops)
											{
												if (pmid.kind == pipeline::OpKind::FILTER ||
												    pmid.kind == pipeline::OpKind::PROJECTION)
													continue;
												if ((pmid.kind == pipeline::OpKind::HASH_JOIN ||
												     pmid.kind == pipeline::OpKind::HASH_JOIN_PROBE) &&
												    (pmid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
												     pmid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI))
													continue;
												scan_ops_safe = false;
												break;
											}
											if (!scan_ops_safe)
												continue;

											const PhysicalOperator *scan_cur = opt_agg->children[0].get();
											ColumnRef scan_ref = grp_col_expr->binding;
											while (scan_cur != nullptr)
											{
												if (scan_cur->type == PhysicalOperatorType::TABLE_SCAN)
												{
													const auto *opt_scan = static_cast<const PhysicalTableScan *>(scan_cur);
													if (prod_pipe.source.body.seq_scan.relid == opt_scan->relid &&
													    scan_ref.table_index == opt_scan->table_index &&
													    scan_ref.IsValid())
													{
														auto &stf = prod_pipe.source.body.seq_scan.topn_filter;
														stf.topn_channel_id = agg_ch_id;
														stf.attno = static_cast<uint16_t>(scan_ref.column_index.index + 1);
														stf.storage_phys = lead_bank;
														stf.asc = agg_tf.asc;
														stf.nulls_first = agg_tf.nulls_first;
														stf.has_null = agg_tf.has_null;
														stf.enabled = 1;
														stf.is_hash_agg_channel = 1;
													}
													break;
												}
												if (scan_cur->type == PhysicalOperatorType::FILTER &&
												    scan_cur->children.size() == 1)
												{
													scan_cur = scan_cur->children[0].get();
													continue;
												}
												if (scan_cur->type == PhysicalOperatorType::PROJECTION &&
												    scan_cur->children.size() == 1)
												{
													const auto *sproj = static_cast<const PhysicalProjection *>(scan_cur);
													bool sremapped = false;
													for (size_t pi = 0; pi < sproj->outputs.size() && pi < sproj->select_list.size(); ++pi)
													{
														if (sproj->outputs[pi].binding == scan_ref)
														{
															const auto *scr = dynamic_cast<const BoundColumnRefExpression *>(sproj->select_list[pi]);
															if (scr == nullptr)
																break;
															scan_ref = scr->binding;
															sremapped = true;
															break;
														}
													}
													if (scan_ref.table_index == sproj->table_index && !sremapped)
														break;
													scan_cur = sproj->children[0].get();
													continue;
												}
												if (scan_cur->type == PhysicalOperatorType::HASH_JOIN &&
												    scan_cur->children.size() == 2)
												{
													const auto *sjoin = static_cast<const PhysicalHashJoin *>(scan_cur);
													if (sjoin->join_type != yaap::JOIN_INNER &&
													    sjoin->join_type != yaap::JOIN_SEMI)
														break;
													scan_cur = sjoin->build_left
														? sjoin->children[1].get()
														: sjoin->children[0].get();
													continue;
												}
												break;
											}
										}
									}
								}
							}
						}
					}

					out = std::move(child);
					return true;
				}
				const uint32_t max_rows = std::max<uint32_t>(256u,
					std::min<uint32_t>(16384u,
						std::max<uint32_t>(
							child.estimated_groups,
							static_cast<uint32_t>(std::min<size_t>(order.estimated_cardinality, 16384u)))));
				pipeline::OpDescriptor desc{};
				desc.kind = pipeline::OpKind::ORDER;
				desc.body.order.sort_keys = sort_keys_slice;
				desc.body.order.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
				desc.body.order.key_layout = payload_layout_off;
				desc.body.order.payload_layout = payload_layout_off;
				desc.body.order.limit_count = limit_count;
				desc.body.order.limit_offset = limit_offset;
				desc.body.order.limit_param_slot = limit_param_slot;
				desc.body.order.offset_param_slot = offset_param_slot;
				desc.body.order.limit_with_ties = limit.with_ties;
				desc.body.order.has_limit = has_limit;
				desc.body.order.max_rows = max_rows;
				child.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, desc);
				out = std::move(child);
				return true;
			}

			if (limit.with_ties)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer limit rejected: WITH TIES without ORDER BY");
				return false;
			}
			CompiledStream child;
			if (!CompileOptimizerNode(*limit.children[0], lctx, child) || !child.valid())
				return false;
			pipeline::OpDescriptor desc{};
			desc.kind = pipeline::OpKind::LIMIT;
			desc.body.limit.limit_count = limit_count;
			desc.body.limit.limit_offset = limit_offset;
			desc.body.limit.limit_param_slot = limit_param_slot;
			desc.body.limit.offset_param_slot = offset_param_slot;
			desc.body.limit.has_limit = has_limit;
			lctx.builder->AppendMidOp(child.pipeline_id, desc, true);
			out = std::move(child);
			return true;
		}

		case PhysicalOperatorType::EXPAND_ROWS:
		{
			const auto &expand = static_cast<const PhysicalExpandRows &>(op);
			if (expand.children.size() != 1 || expand.children[0] == nullptr ||
				expand.repeat_count == nullptr)
				return false;

			CompiledStream child;
			if (!CompileOptimizerNode(*expand.children[0], lctx, child) ||
				!child.valid())
				return false;

			const auto *cnt_expr = dynamic_cast<const BoundColumnRefExpression *>(expand.repeat_count);
			if (cnt_expr == nullptr)
				return false;
			ColumnRef cnt_ref{};
			const ColumnSchema *cnt_col = nullptr;
			if (!LookupNamedExprInputColumn(cnt_expr, &child.outputs, child.cols, child.schema, cnt_ref, cnt_col) ||
				cnt_col == nullptr ||
				yaap::core::CanonicalBankType(cnt_col->storage_phys) != yaap::core::PhysicalType::INT64)
				return false;

			const yaap::core::RelOffset schema_off = PackSchemaDescriptor(lctx.builder->arena(), child.schema);
			if (schema_off.empty())
				return false;

			pipeline::OpDescriptor desc{};
			desc.kind = pipeline::OpKind::EXPAND_ROWS;
			desc.body.expand_rows.schema = schema_off;
			desc.body.expand_rows.count_slot = cnt_col->chunk_slot;
			lctx.builder->AppendMidOp(child.pipeline_id, desc, false);
			out = std::move(child);
			return true;
		}

		default:
			return false;
	}
}

}  // namespace compiler_detail

}  // namespace pg_yaap
