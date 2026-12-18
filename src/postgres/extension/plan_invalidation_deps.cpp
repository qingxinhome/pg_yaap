#include "plan_invalidation_deps.hpp"

#include <algorithm>
#include <cstring>

#include "expression/expression.hpp"
#include "physical/physical_plan.hpp"
#include "postgres/functions/function_binder.hpp"

namespace pg_yaap {

namespace {

bool
PhysicalExprListHasPlanTimeFalseOrNull(const std::vector<yaap::Expression *> &exprs) noexcept
{
	for (const yaap::Expression *e : exprs)
	{
		if (e == nullptr || e->type != yaap::ExpressionType::BOUND_CONSTANT)
			continue;
		const auto *c = static_cast<const yaap::BoundConstantExpression *>(e);
		if (c->IsFromRuntimeContradiction() || (c->IsRuntimeDerived() && !c->IsFromNotNullTest()))
			continue;
		if (c->IsNull())
			return true;
		if (c->return_type.id == yaap::core::LogicalTypeId::BOOLEAN &&
			((c->val.HasInt64() && c->val.GetInt64() == 0) ||
			 c->Text() == "false" || c->Text() == "FALSE" || c->Text() == "f" || c->Text() == "0"))
			return true;
	}
	return false;
}

bool
PhysicalSubtreeIsPlanTimePullUpEmpty(const yaap::PhysicalOperator *op) noexcept
{
	if (op == nullptr)
		return false;
	switch (op->type)
	{
		case yaap::PhysicalOperatorType::LIMIT:
		case yaap::PhysicalOperatorType::WINDOW:
		case yaap::PhysicalOperatorType::DISTINCT:
		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		case yaap::PhysicalOperatorType::SET_OPERATION:
		case yaap::PhysicalOperatorType::MATERIALIZED_CTE:
		case yaap::PhysicalOperatorType::RECURSIVE_CTE:
			return false;
		case yaap::PhysicalOperatorType::VALUES_SCAN:
			return static_cast<const yaap::PhysicalValuesScan &>(*op).rows.empty();
		case yaap::PhysicalOperatorType::TABLE_SCAN:
			return PhysicalExprListHasPlanTimeFalseOrNull(
				static_cast<const yaap::PhysicalTableScan &>(*op).filters);
		case yaap::PhysicalOperatorType::FILTER:
		{
			const auto &flt = static_cast<const yaap::PhysicalFilter &>(*op);
			if (PhysicalExprListHasPlanTimeFalseOrNull(flt.expressions))
				return true;
			return flt.children.size() == 1 &&
				   PhysicalSubtreeIsPlanTimePullUpEmpty(flt.children[0].get());
		}
		case yaap::PhysicalOperatorType::PROJECTION:
		case yaap::PhysicalOperatorType::ORDER_BY:
		case yaap::PhysicalOperatorType::EXPAND_ROWS:
			return op->children.size() == 1 &&
				   PhysicalSubtreeIsPlanTimePullUpEmpty(op->children[0].get());
		case yaap::PhysicalOperatorType::CROSS_PRODUCT:
			return op->children.size() == 2 &&
				   (PhysicalSubtreeIsPlanTimePullUpEmpty(op->children[0].get()) ||
					PhysicalSubtreeIsPlanTimePullUpEmpty(op->children[1].get()));
		case yaap::PhysicalOperatorType::HASH_JOIN:
		{
			const auto &hj = static_cast<const yaap::PhysicalHashJoin &>(*op);
			if (op->children.size() != 2)
				return false;
			if (hj.join_type == yaap::JOIN_INNER &&
				PhysicalExprListHasPlanTimeFalseOrNull(hj.conditions))
				return true;
			const bool l_empty = PhysicalSubtreeIsPlanTimePullUpEmpty(op->children[0].get());
			const bool r_empty = PhysicalSubtreeIsPlanTimePullUpEmpty(op->children[1].get());
			if (hj.join_type == yaap::JOIN_INNER || hj.join_type == yaap::JOIN_SEMI)
				return l_empty || r_empty;
			if (hj.join_type == yaap::JOIN_LEFT || hj.join_type == yaap::JOIN_ANTI ||
				hj.join_type == yaap::JOIN_MARK || hj.join_type == yaap::JOIN_SINGLE)
				return l_empty;
			if (hj.join_type == yaap::JOIN_RIGHT)
				return r_empty;
			if (hj.join_type == yaap::JOIN_FULL)
				return l_empty && r_empty;
			return false;
		}
		default:
			return false;
	}
}

void
CollectLogicalTypeDeps(const yaap::core::LogicalType &lt, OptimizerPlanBundle &bundle)
{
	if (!lt.IsValid())
		return;
	if (lt.collation_tag != 0)
		AppendUniquePlanOid(bundle.inval_collation_oids, lt.collation_tag);
	if (lt.id == yaap::core::LogicalTypeId::EXTERNAL && lt.ext_handle != yaap::core::kInvalidTypeHandle)
	{
		const auto *ext = bundle.type_registry.Find(lt.ext_handle);
		if (ext != nullptr && ext->host_type_tag != 0)
			AppendUniquePlanOid(bundle.inval_type_oids, ext->host_type_tag);
	}
}

void
CollectExprPlanDeps(yaap::Expression *expr,
					OptimizerPlanBundle &bundle,
					bool skip_acl_checks = false)
{
	if (expr == nullptr)
		return;
	CollectLogicalTypeDeps(expr->return_type, bundle);
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto &fn = static_cast<yaap::BoundFunctionExpression &>(*expr);
			if (fn.bound_fn.properties.placement == yaap::core::ExecutionPlacement::LEADER_ONLY)
				bundle.requires_leader_only = true;
			if (fn.bound_fn.provider == yaap::core::FunctionProviderKind::HOST_ADAPTER)
			{
				auto *data = fn.bound_fn.host_payload.data();
				const size_t len = fn.bound_fn.host_payload.size();
				if (yaap::postgres::IsPgScalarFuncPayload(data, len))
				{
					yaap::postgres::PgFuncBindingPayload payload{};
					std::memcpy(&payload, data, sizeof(payload));
					AppendUniquePlanOid(bundle.inval_func_oids, payload.func_oid);
					if (skip_acl_checks)
					{
						if (payload.skip_acl_check == 0)
						{
							payload.skip_acl_check = 1;
							std::memcpy(data, &payload, sizeof(payload));
						}
					}
					else if (payload.skip_acl_check == 0)
					{
						AppendUniquePlanOid(bundle.acl_check_func_oids, payload.func_oid);
					}
				}
				else if (yaap::postgres::IsPgScalarArrayOpPayload(data, len))
				{
					yaap::postgres::PgScalarArrayOpPayload payload{};
					std::memcpy(&payload, data, sizeof(payload));
					AppendUniquePlanOid(bundle.inval_func_oids, payload.op_func_oid);
					if (skip_acl_checks)
					{
						if (payload.skip_acl_check == 0)
						{
							payload.skip_acl_check = 1;
							std::memcpy(data, &payload, sizeof(payload));
						}
					}
					else if (payload.skip_acl_check == 0)
					{
						AppendUniquePlanOid(bundle.acl_check_func_oids, payload.op_func_oid);
					}
				}
			}
			for (auto &ch : fn.children)
				CollectExprPlanDeps(ch.get(), bundle, skip_acl_checks);
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto &agg = static_cast<yaap::BoundAggregateExpression &>(*expr);
			for (auto &ch : agg.children)
				CollectExprPlanDeps(ch.get(), bundle, skip_acl_checks);
			if (agg.filter_expr)
				CollectExprPlanDeps(agg.filter_expr.get(), bundle, skip_acl_checks);
			for (auto &ok : agg.order_by)
			{
				if (ok.collation_tag != 0)
					AppendUniquePlanOid(bundle.inval_collation_oids, ok.collation_tag);
				CollectExprPlanDeps(ok.expr.get(), bundle, skip_acl_checks);
			}
			for (auto &da : agg.direct_args)
				CollectExprPlanDeps(da.get(), bundle, skip_acl_checks);
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			auto &conj = static_cast<yaap::BoundConjunctionExpression &>(*expr);
			for (auto &ch : conj.children)
				CollectExprPlanDeps(ch.get(), bundle, skip_acl_checks);
			break;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto &c = static_cast<yaap::BoundCaseExpression &>(*expr);
			for (auto &chk : c.case_checks)
			{
				CollectExprPlanDeps(chk.when_expr.get(), bundle, skip_acl_checks);
				CollectExprPlanDeps(chk.then_expr.get(), bundle, skip_acl_checks);
			}
			CollectExprPlanDeps(c.else_expr.get(), bundle, skip_acl_checks);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto &cast = static_cast<yaap::BoundCastExpression &>(*expr);
			if (cast.bound_fn.properties.placement == yaap::core::ExecutionPlacement::LEADER_ONLY)
				bundle.requires_leader_only = true;
			if (cast.bound_fn.provider == yaap::core::FunctionProviderKind::HOST_ADAPTER &&
				yaap::postgres::IsPgScalarFuncPayload(
					cast.bound_fn.host_payload.data(), cast.bound_fn.host_payload.size()))
			{
				yaap::postgres::PgFuncBindingPayload payload{};
				std::memcpy(&payload, cast.bound_fn.host_payload.data(), sizeof(payload));
				AppendUniquePlanOid(bundle.inval_func_oids, payload.func_oid);
				if (skip_acl_checks)
				{
					if (payload.skip_acl_check == 0)
					{
						payload.skip_acl_check = 1;
						std::memcpy(cast.bound_fn.host_payload.data(), &payload, sizeof(payload));
					}
				}
				else if (payload.skip_acl_check == 0)
				{
					AppendUniquePlanOid(bundle.acl_check_func_oids, payload.func_oid);
				}
			}
			CollectExprPlanDeps(cast.child.get(), bundle, skip_acl_checks);
			break;
		}
		case yaap::ExpressionType::BOUND_PARAM:
		{
			const auto &p = static_cast<const yaap::BoundParamExpression &>(*expr);
			AppendUniquePlanOid(bundle.inval_type_oids, p.type_tag);
			AppendUniquePlanOid(bundle.inval_collation_oids, p.collation_tag);
			break;
		}
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		{
			const auto &sv = static_cast<const yaap::BoundSqlValueExpression &>(*expr);
			AppendUniquePlanOid(bundle.inval_type_oids, sv.type_tag);
			break;
		}
		default:
			break;
	}
}

void
CollectOptimizerPlanDepsImpl(yaap::PhysicalOperator *op,
							 OptimizerPlanBundle &bundle,
							 bool skip_acl_checks)
{
	if (op == nullptr)
		return;
	bool child_skip_acl = skip_acl_checks;
	switch (op->type)
	{
		case yaap::PhysicalOperatorType::TABLE_SCAN:
		{
			auto &scan = static_cast<yaap::PhysicalTableScan &>(*op);
			const bool scan_dummy =
				skip_acl_checks || PhysicalExprListHasPlanTimeFalseOrNull(scan.filters);
			AppendUniquePlanOid(bundle.relation_oids, static_cast<uint32_t>(scan.relid));
			for (const auto &leaf : scan.partitions)
				AppendUniquePlanOid(bundle.relation_oids, static_cast<uint32_t>(leaf.relid));
			for (const auto &ct : scan.column_types)
				CollectLogicalTypeDeps(ct.logical_type, bundle);
			for (yaap::Expression *e : scan.filters)
				CollectExprPlanDeps(e, bundle, scan_dummy);
			if (scan.access_path.IsIndexOrBitmap())
			{
				auto collect_key_deps = [&](const yaap::IndexScanKeyBound &kb) {
					AppendUniquePlanOid(bundle.inval_func_oids, kb.op_func_id);
					if (!scan_dummy)
						AppendUniquePlanOid(bundle.acl_check_func_oids, kb.op_func_id);
					AppendUniquePlanOid(bundle.inval_type_oids, kb.rhs_type_tag);
					AppendUniquePlanOid(bundle.inval_type_oids, kb.array_type_tag);
					AppendUniquePlanOid(bundle.inval_type_oids, kb.subtype_tag);
					AppendUniquePlanOid(bundle.inval_collation_oids, kb.collation_tag);
					for (const yaap::Expression *arg : kb.args)
						CollectExprPlanDeps(const_cast<yaap::Expression *>(arg), bundle, scan_dummy);
				};
				AppendUniquePlanOid(bundle.relation_oids, scan.access_path.index_id);
				for (uint32_t pid : scan.access_path.partition_index_ids)
					AppendUniquePlanOid(bundle.relation_oids, pid);
				for (const auto &kb : scan.access_path.index_keys)
					collect_key_deps(kb);
				for (const auto &bn : scan.access_path.bitmap_nodes)
				{
					AppendUniquePlanOid(bundle.relation_oids, bn.index_id);
					for (uint32_t pid : bn.partition_index_ids)
						AppendUniquePlanOid(bundle.relation_oids, pid);
					for (const auto &kb : bn.keys)
						collect_key_deps(kb);
				}
			}
			break;
		}
		case yaap::PhysicalOperatorType::DUMMY_SCAN:
			break;
		case yaap::PhysicalOperatorType::VALUES_SCAN:
		{
			auto &values = static_cast<yaap::PhysicalValuesScan &>(*op);
			for (auto &row : values.rows)
			{
				for (yaap::Expression *e : row)
					CollectExprPlanDeps(e, bundle, skip_acl_checks);
			}
			break;
		}
		case yaap::PhysicalOperatorType::PROJECTION:
		{
			auto &proj = static_cast<yaap::PhysicalProjection &>(*op);
			for (yaap::Expression *e : proj.select_list)
				CollectExprPlanDeps(e, bundle, skip_acl_checks);
			break;
		}
		case yaap::PhysicalOperatorType::FILTER:
		{
			auto &filter = static_cast<yaap::PhysicalFilter &>(*op);
			const bool filter_dummy =
				skip_acl_checks || PhysicalExprListHasPlanTimeFalseOrNull(filter.expressions);
			for (yaap::Expression *e : filter.expressions)
				CollectExprPlanDeps(e, bundle, filter_dummy);
			child_skip_acl = filter_dummy;
			break;
		}
		case yaap::PhysicalOperatorType::DISTINCT:
		{
			auto &distinct = static_cast<yaap::PhysicalDistinct &>(*op);
			for (yaap::Expression *e : distinct.expressions)
				CollectExprPlanDeps(e, bundle, skip_acl_checks);
			break;
		}
		case yaap::PhysicalOperatorType::LIMIT:
		{
			auto &limit = static_cast<yaap::PhysicalLimit &>(*op);
			CollectExprPlanDeps(limit.limit_count, bundle, skip_acl_checks);
			CollectExprPlanDeps(limit.limit_offset, bundle, skip_acl_checks);
			break;
		}
		case yaap::PhysicalOperatorType::EXPAND_ROWS:
		{
			auto &expand = static_cast<yaap::PhysicalExpandRows &>(*op);
			CollectExprPlanDeps(expand.repeat_count, bundle, skip_acl_checks);
			break;
		}
		case yaap::PhysicalOperatorType::WINDOW:
		{
			auto &win = static_cast<yaap::PhysicalWindow &>(*op);
			for (auto &pp : win.pre_projections)
			{
				CollectLogicalTypeDeps(pp.logical_type, bundle);
				CollectExprPlanDeps(pp.expr, bundle, skip_acl_checks);
			}
			for (auto &we : win.window_exprs)
			{
				for (yaap::Expression *e : we.args)
					CollectExprPlanDeps(e, bundle, skip_acl_checks);
				if (we.filter_expr != nullptr)
					CollectExprPlanDeps(we.filter_expr, bundle, skip_acl_checks);
			}
			for (yaap::Expression *e : win.partitions)
				CollectExprPlanDeps(e, bundle, skip_acl_checks);
			for (yaap::Expression *e : win.orders)
				CollectExprPlanDeps(e, bundle, skip_acl_checks);
			break;
		}
		case yaap::PhysicalOperatorType::CROSS_PRODUCT:
		{
			if (PhysicalSubtreeIsPlanTimePullUpEmpty(op))
				child_skip_acl = true;
			break;
		}
		case yaap::PhysicalOperatorType::HASH_JOIN:
		{
			auto &join = static_cast<yaap::PhysicalHashJoin &>(*op);
			const bool join_dummy = skip_acl_checks || PhysicalSubtreeIsPlanTimePullUpEmpty(op);
			for (auto &kp : join.left_key_projections)
			{
				CollectLogicalTypeDeps(kp.logical_type, bundle);
				CollectExprPlanDeps(kp.expr, bundle, join_dummy);
			}
			for (auto &kp : join.right_key_projections)
			{
				CollectLogicalTypeDeps(kp.logical_type, bundle);
				CollectExprPlanDeps(kp.expr, bundle, join_dummy);
			}
			for (yaap::Expression *e : join.conditions)
				CollectExprPlanDeps(e, bundle, join_dummy);
			child_skip_acl = join_dummy;
			break;
		}
		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		{
			auto &agg = static_cast<yaap::PhysicalHashAggregate &>(*op);
			for (auto &pp : agg.pre_projections)
			{
				CollectLogicalTypeDeps(pp.logical_type, bundle);
				CollectExprPlanDeps(pp.expr, bundle, skip_acl_checks);
			}
			for (yaap::Expression *e : agg.groups)
				CollectExprPlanDeps(e, bundle, skip_acl_checks);
			for (yaap::Expression *e : agg.expressions)
				CollectExprPlanDeps(e, bundle, skip_acl_checks);
			break;
		}
		case yaap::PhysicalOperatorType::ORDER_BY:
		{
			auto &ord = static_cast<yaap::PhysicalOrderBy &>(*op);
			for (yaap::Expression *e : ord.orders)
				CollectExprPlanDeps(e, bundle, skip_acl_checks);
			break;
		}
		default:
			break;
	}
	for (auto &child : op->children)
		CollectOptimizerPlanDepsImpl(child.get(), bundle, child_skip_acl);
}

}  // namespace

void
AppendUniquePlanOid(std::vector<uint32_t> &dst, uint32_t oid)
{
	if (oid == 0)
		return;
	if (std::find(dst.begin(), dst.end(), oid) == dst.end())
		dst.push_back(oid);
}

void
CollectOptimizerPlanDeps(yaap::PhysicalOperator *op, OptimizerPlanBundle &bundle)
{
	CollectOptimizerPlanDepsImpl(op, bundle, /*skip_acl_checks=*/false);
}

}  // namespace pg_yaap
