#include "optimizer/physical/physical_plan_validator.hpp"

#include "optimizer/analysis/binding_analysis.hpp"

#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
ExpressionContainsBoundAggregate(const Expression *expression, bool allow_root_aggregate = false)
{
	if (expression == nullptr) {
		return false;
	}
	if (expression->type == ExpressionType::BOUND_AGGREGATE) {
		const auto *aggregate = static_cast<const BoundAggregateExpression *>(expression);
		for (const auto &child : aggregate->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		if (aggregate->filter_expr && ExpressionContainsBoundAggregate(aggregate->filter_expr.get(), false)) {
			return true;
		}
		for (const auto &ok : aggregate->order_by) {
			if (ExpressionContainsBoundAggregate(ok.expr.get(), false)) {
				return true;
			}
		}
		for (const auto &da : aggregate->direct_args) {
			if (ExpressionContainsBoundAggregate(da.get(), false)) {
				return true;
			}
		}
		return !allow_root_aggregate;
	}
	if (expression->type == ExpressionType::BOUND_FUNCTION) {
		const auto *function = static_cast<const BoundFunctionExpression *>(expression);
		for (const auto &child : function->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		if (function->filter_expr && ExpressionContainsBoundAggregate(function->filter_expr.get(), false)) {
			return true;
		}
		return false;
	}
	if (expression->type == ExpressionType::BOUND_CONJUNCTION) {
		const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
		for (const auto &child : conjunction->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		return false;
	}
	if (expression->type == ExpressionType::BOUND_CASE) {
		const auto *c = static_cast<const BoundCaseExpression *>(expression);
		for (const auto &chk : c->case_checks) {
			if (ExpressionContainsBoundAggregate(chk.when_expr.get(), false) ||
				ExpressionContainsBoundAggregate(chk.then_expr.get(), false)) {
				return true;
			}
		}
		return c->else_expr && ExpressionContainsBoundAggregate(c->else_expr.get(), false);
	}
	if (expression->type == ExpressionType::BOUND_CAST) {
		return ExpressionContainsBoundAggregate(
			static_cast<const BoundCastExpression *>(expression)->child.get(), false);
	}
	if (expression->type == ExpressionType::BOUND_SUBQUERY) {
		const auto *subquery = static_cast<const BoundSubqueryExpression *>(expression);
		for (const auto &child : subquery->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
	}
	return false;
}

void
VerifyNoBoundAggregateExpressions(const std::vector<Expression *> &expressions,
								  const char *context,
								  bool allow_root_aggregate = false)
{
	for (const Expression *expression : expressions) {
		if (ExpressionContainsBoundAggregate(expression, allow_root_aggregate)) {
			throw UnsupportedQueryException(
				std::string("Unsupported query shape: uncanonicalized aggregate expression remains in ") + context);
		}
	}
}

}  // namespace

void
ValidatePhysicalPlan(const PhysicalOperator &op)
{
	for (const auto &child : op.children) {
		if (child != nullptr) {
			ValidatePhysicalPlan(*child);
		}
	}

	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			const auto &scan = static_cast<const PhysicalTableScan &>(op);
			VerifyNoBoundAggregateExpressions(scan.filters, "PhysicalTableScan.filters");
			return;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
			return;
		case PhysicalOperatorType::VALUES_SCAN: {
			const auto &values = static_cast<const PhysicalValuesScan &>(op);
			for (const auto &row : values.rows) {
				VerifyNoBoundAggregateExpressions(row, "PhysicalValuesScan.rows");
			}
			return;
		}
		case PhysicalOperatorType::PROJECTION: {
			const auto &projection = static_cast<const PhysicalProjection &>(op);
			VerifyNoBoundAggregateExpressions(projection.select_list, "PhysicalProjection.select_list");
			return;
		}
		case PhysicalOperatorType::FILTER: {
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			VerifyNoBoundAggregateExpressions(filter.expressions, "PhysicalFilter.expressions");
			return;
		}
		case PhysicalOperatorType::DISTINCT: {
			const auto &distinct = static_cast<const PhysicalDistinct &>(op);
			VerifyNoBoundAggregateExpressions(distinct.expressions, "PhysicalDistinct.expressions");
			return;
		}
		case PhysicalOperatorType::LIMIT: {
			const auto &limit = static_cast<const PhysicalLimit &>(op);
			std::vector<Expression *> limit_exprs;
			if (limit.limit_count != nullptr) {
				limit_exprs.push_back(limit.limit_count);
			}
			if (limit.limit_offset != nullptr) {
				limit_exprs.push_back(limit.limit_offset);
			}
			VerifyNoBoundAggregateExpressions(limit_exprs, "PhysicalLimit");
			return;
		}
		case PhysicalOperatorType::EXPAND_ROWS: {
			const auto &expand = static_cast<const PhysicalExpandRows &>(op);
			if (expand.repeat_count != nullptr) {
				VerifyNoBoundAggregateExpressions({expand.repeat_count}, "PhysicalExpandRows.repeat_count");
			}
			return;
		}
		case PhysicalOperatorType::WINDOW: {
			const auto &window = static_cast<const PhysicalWindow &>(op);
			VerifyNoBoundAggregateExpressions(window.partitions, "PhysicalWindow.partitions");
			VerifyNoBoundAggregateExpressions(window.orders, "PhysicalWindow.orders");
			for (const auto &pw : window.window_exprs) {
				VerifyNoBoundAggregateExpressions(pw.args, "PhysicalWindow.window_exprs.args");
				if (pw.filter_expr != nullptr) {
					VerifyNoBoundAggregateExpressions(
						std::vector<Expression *>{pw.filter_expr},
						"PhysicalWindow.window_exprs.filter_expr");
				}
			}
			return;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			const auto &join = static_cast<const PhysicalHashJoin &>(op);
			VerifyNoBoundAggregateExpressions(join.conditions, "PhysicalHashJoin.conditions");
			return;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto &aggregate = static_cast<const PhysicalHashAggregate &>(op);
			VerifyNoBoundAggregateExpressions(aggregate.groups, "PhysicalHashAggregate.groups");
			VerifyNoBoundAggregateExpressions(aggregate.expressions, "PhysicalHashAggregate.expressions", true);
			return;
		}
		case PhysicalOperatorType::ORDER_BY: {
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			VerifyNoBoundAggregateExpressions(order.orders, "PhysicalOrderBy.orders");
			return;
		}
		case PhysicalOperatorType::SET_OPERATION:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::MATERIALIZED_CTE:
		case PhysicalOperatorType::RECURSIVE_CTE:
		case PhysicalOperatorType::CTE_SCAN:
		case PhysicalOperatorType::CROSS_PRODUCT:
			return;
	}
}

namespace {

using BindingSet = std::set<BindingKey>;

BindingSet
CollectOutputBindings(const PhysicalOperator &op)
{
	BindingSet out;
	for (const auto &col : op.outputs) {
		out.insert(ToBindingKey(col.binding));
	}
	return out;
}

void
VerifyExpressionBindings(const Expression *expr,
						 const BindingSet &avail,
						 const char *context)
{
	if (expr == nullptr) {
		return;
	}
	std::set<BindingKey> refs;
	CollectExpressionBindings(expr, refs);
	for (const auto &key : refs) {
		if (avail.count(key) == 0) {
			throw UnsupportedQueryException(
				std::string("Invalid physical plan: unresolved column binding (table=") +
				std::to_string(key.first) + ", col=" + std::to_string(key.second) +
				") in " + context);
		}
	}
}

void
VerifyExpressionListBindings(const std::vector<Expression *> &exprs,
							 const BindingSet &avail,
							 const char *context)
{
	for (const Expression *expr : exprs) {
		VerifyExpressionBindings(expr, avail, context);
	}
}

}  // namespace

void
ValidatePhysicalPlanBindings(const PhysicalOperator &op)
{
	for (const auto &child : op.children) {
		if (child != nullptr) {
			ValidatePhysicalPlanBindings(*child);
		}
	}

	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			const auto &scan = static_cast<const PhysicalTableScan &>(op);
			BindingSet avail = CollectOutputBindings(scan);
			for (size_t i = 0; i < scan.column_types.size(); ++i) {
				avail.insert({scan.table_index.index, i});
			}
			VerifyExpressionListBindings(scan.filters, avail, "PhysicalTableScan.filters");
			return;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
			return;
		case PhysicalOperatorType::VALUES_SCAN: {
			const auto &values = static_cast<const PhysicalValuesScan &>(op);
			BindingSet avail;
			for (const auto &row : values.rows) {
				VerifyExpressionListBindings(row, avail, "PhysicalValuesScan.rows");
			}
			return;
		}
		case PhysicalOperatorType::PROJECTION: {
			const auto &projection = static_cast<const PhysicalProjection &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionListBindings(projection.select_list, avail, "PhysicalProjection.select_list");
			return;
		}
		case PhysicalOperatorType::FILTER: {
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionListBindings(filter.expressions, avail, "PhysicalFilter.expressions");
			return;
		}
		case PhysicalOperatorType::DISTINCT: {
			const auto &distinct = static_cast<const PhysicalDistinct &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionListBindings(distinct.expressions, avail, "PhysicalDistinct.expressions");
			return;
		}
		case PhysicalOperatorType::LIMIT: {
			const auto &limit = static_cast<const PhysicalLimit &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionBindings(limit.limit_count, avail, "PhysicalLimit.limit_count");
			VerifyExpressionBindings(limit.limit_offset, avail, "PhysicalLimit.limit_offset");
			return;
		}
		case PhysicalOperatorType::EXPAND_ROWS: {
			const auto &expand = static_cast<const PhysicalExpandRows &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionBindings(expand.repeat_count, avail, "PhysicalExpandRows.repeat_count");
			return;
		}
		case PhysicalOperatorType::WINDOW: {
			const auto &window = static_cast<const PhysicalWindow &>(op);
			BindingSet child_avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			BindingSet avail = child_avail;
			for (const auto &pp : window.pre_projections) {
				VerifyExpressionBindings(pp.expr, child_avail, "PhysicalWindow.pre_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			VerifyExpressionListBindings(window.partitions, avail, "PhysicalWindow.partitions");
			VerifyExpressionListBindings(window.orders, avail, "PhysicalWindow.orders");
			for (const auto &pw : window.window_exprs) {
				VerifyExpressionListBindings(pw.args, avail, "PhysicalWindow.window_exprs.args");
				VerifyExpressionBindings(pw.filter_expr, avail, "PhysicalWindow.window_exprs.filter_expr");
			}
			return;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			const auto &join = static_cast<const PhysicalHashJoin &>(op);
			BindingSet left_avail = (op.children.size() > 0 && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			BindingSet right_avail = (op.children.size() > 1 && op.children[1] != nullptr)
				? CollectOutputBindings(*op.children[1])
				: BindingSet{};
			BindingSet avail = left_avail;
			avail.insert(right_avail.begin(), right_avail.end());
			for (const auto &pp : join.left_key_projections) {
				VerifyExpressionBindings(pp.expr, left_avail, "PhysicalHashJoin.left_key_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			for (const auto &pp : join.right_key_projections) {
				VerifyExpressionBindings(pp.expr, right_avail, "PhysicalHashJoin.right_key_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			VerifyExpressionListBindings(join.conditions, avail, "PhysicalHashJoin.conditions");
			return;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto &aggregate = static_cast<const PhysicalHashAggregate &>(op);
			BindingSet child_avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			BindingSet avail = child_avail;
			for (const auto &pp : aggregate.pre_projections) {
				VerifyExpressionBindings(pp.expr, child_avail, "PhysicalHashAggregate.pre_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			VerifyExpressionListBindings(aggregate.groups, avail, "PhysicalHashAggregate.groups");
			VerifyExpressionListBindings(aggregate.expressions, avail, "PhysicalHashAggregate.expressions");
			return;
		}
		case PhysicalOperatorType::ORDER_BY: {
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionListBindings(order.orders, avail, "PhysicalOrderBy.orders");
			return;
		}
		case PhysicalOperatorType::SET_OPERATION:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::MATERIALIZED_CTE:
		case PhysicalOperatorType::RECURSIVE_CTE:
		case PhysicalOperatorType::CTE_SCAN:
		case PhysicalOperatorType::CROSS_PRODUCT:
			return;
	}
}

}  // namespace yaap
