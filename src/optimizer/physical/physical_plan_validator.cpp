#include "optimizer/physical/physical_plan_validator.hpp"

#include <string>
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

}  // namespace yaap
