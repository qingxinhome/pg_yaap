#include "optimizer/physical/aggregate_canonicalizer.hpp"

#include "optimizer/analysis/expression_identity.hpp"

#include <memory>
#include <string>
#include <utility>

namespace yaap {

namespace {

using OutputColumn = PhysicalOperator::OutputColumn;

struct AggregateRewriteCandidate {
	const Expression *produced_expr = nullptr;
	std::unique_ptr<Expression> replacement;
};

bool
OutputBindingVisible(const ColumnBinding &binding,
					 const std::vector<OutputColumn> &visible_outputs)
{
	for (const auto &output : visible_outputs) {
		if (output.binding.table_index.index == binding.table_index.index &&
			output.binding.column_index.index == binding.column_index.index) {
			return true;
		}
	}
	return false;
}

void
CollectAggregateProducedColumns(
	const BoundAggregateExpression *aggregate_expr,
	const PhysicalOperator *source_op,
	const std::vector<OutputColumn> &visible_outputs,
	std::vector<std::unique_ptr<Expression>> &matches)
{
	if (aggregate_expr == nullptr || source_op == nullptr) {
		return;
	}
	if (source_op->type == PhysicalOperatorType::PROJECTION &&
		source_op->children.size() == 1 &&
		source_op->children[0] != nullptr) {
		const auto *projection = static_cast<const PhysicalProjection *>(source_op);
		std::vector<std::unique_ptr<Expression>> child_matches;
		CollectAggregateProducedColumns(
			aggregate_expr, projection->children[0].get(), projection->children[0]->outputs, child_matches);
		for (const auto &child_match : child_matches) {
			if (!child_match || child_match->type != ExpressionType::BOUND_COLUMN_REF) {
				continue;
			}
			const auto &target_ref = static_cast<const BoundColumnRefExpression &>(*child_match);
			for (size_t idx = 0; idx < projection->select_list.size(); ++idx) {
				const Expression *sel = projection->select_list[idx];
				if (sel != nullptr && sel->type == ExpressionType::BOUND_COLUMN_REF) {
					const auto &sel_ref = static_cast<const BoundColumnRefExpression &>(*sel);
					if (sel_ref.binding.table_index.index == target_ref.binding.table_index.index &&
						sel_ref.binding.column_index.index == target_ref.binding.column_index.index) {
						const ColumnBinding proj_binding{projection->table_index, ProjectionIndex{idx}};
						if (OutputBindingVisible(proj_binding, visible_outputs)) {
							matches.push_back(std::make_unique<BoundColumnRefExpression>(
								proj_binding,
								target_ref.table_name,
								target_ref.column_name,
								target_ref.return_type));
						}
					}
				}
			}
		}
		if (!matches.empty()) {
			return;
		}
	}
	if ((source_op->type == PhysicalOperatorType::FILTER ||
		 source_op->type == PhysicalOperatorType::PROJECTION ||
		 source_op->type == PhysicalOperatorType::ORDER_BY ||
		 source_op->type == PhysicalOperatorType::LIMIT ||
		 source_op->type == PhysicalOperatorType::EXPAND_ROWS) &&
		source_op->children.size() == 1 &&
		source_op->children[0] != nullptr) {
		CollectAggregateProducedColumns(aggregate_expr, source_op->children[0].get(), visible_outputs, matches);
		return;
	}
	if (source_op->type == PhysicalOperatorType::HASH_GROUP_BY) {
		const auto *aggregate = static_cast<const PhysicalHashAggregate *>(source_op);
		for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
			if (!ExpressionsSemanticallyEqual(aggregate->expressions[idx], aggregate_expr)) {
				continue;
			}
			const ColumnBinding binding{aggregate->aggregate_index, ProjectionIndex{idx}};
			if (!OutputBindingVisible(binding, visible_outputs)) {
				continue;
			}
			std::string column_name = idx < aggregate->aggregate_names.size()
				? aggregate->aggregate_names[idx]
				: aggregate_expr->function_name;
			matches.push_back(std::make_unique<BoundColumnRefExpression>(
				binding,
				"agg",
				std::move(column_name),
				aggregate->expressions[idx] ? aggregate->expressions[idx]->return_type : aggregate_expr->return_type));
		}
		return;
	}
	for (const auto &child : source_op->children) {
		CollectAggregateProducedColumns(aggregate_expr, child.get(), visible_outputs, matches);
	}
}

void
CollectAggregateProducedColumnsByFunction(
	const BoundAggregateExpression *aggregate_expr,
	const PhysicalOperator *source_op,
	const std::vector<OutputColumn> &visible_outputs,
	std::vector<AggregateRewriteCandidate> &matches)
{
	if (aggregate_expr == nullptr || source_op == nullptr) {
		return;
	}
	if ((source_op->type == PhysicalOperatorType::FILTER ||
		 source_op->type == PhysicalOperatorType::PROJECTION ||
		 source_op->type == PhysicalOperatorType::ORDER_BY ||
		 source_op->type == PhysicalOperatorType::LIMIT ||
		 source_op->type == PhysicalOperatorType::EXPAND_ROWS) &&
		source_op->children.size() == 1 &&
		source_op->children[0] != nullptr) {
		CollectAggregateProducedColumnsByFunction(aggregate_expr, source_op->children[0].get(), visible_outputs, matches);
		return;
	}
	if (source_op->type == PhysicalOperatorType::HASH_GROUP_BY) {
		const auto *aggregate = static_cast<const PhysicalHashAggregate *>(source_op);
		for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
			const auto *produced = dynamic_cast<const BoundAggregateExpression *>(aggregate->expressions[idx]);
			if (produced == nullptr || produced->function_name != aggregate_expr->function_name) {
				continue;
			}
			const ColumnBinding binding{aggregate->aggregate_index, ProjectionIndex{idx}};
			if (!OutputBindingVisible(binding, visible_outputs)) {
				continue;
			}
			std::string column_name = idx < aggregate->aggregate_names.size()
				? aggregate->aggregate_names[idx]
				: aggregate_expr->function_name;
			matches.push_back(AggregateRewriteCandidate{
				produced,
				std::make_unique<BoundColumnRefExpression>(
					binding,
					"agg",
					std::move(column_name),
					produced->return_type)});
		}
		return;
	}
	for (const auto &child : source_op->children) {
		CollectAggregateProducedColumnsByFunction(aggregate_expr, child.get(), visible_outputs, matches);
	}
}

std::unique_ptr<Expression>
RewriteAggregateExprToProducedColumn(
	const BoundAggregateExpression *aggregate_expr,
	const std::vector<const PhysicalOperator *> &sources)
{
	std::vector<std::unique_ptr<Expression>> matches;
	for (const PhysicalOperator *source : sources) {
		CollectAggregateProducedColumns(aggregate_expr, source, source->outputs, matches);
	}
	if (matches.size() == 1) {
		return std::move(matches[0]);
	}
	if (!matches.empty()) {
		return nullptr;
	}

	std::vector<AggregateRewriteCandidate> function_matches;
	for (const PhysicalOperator *source : sources) {
		CollectAggregateProducedColumnsByFunction(aggregate_expr, source, source->outputs, function_matches);
	}
	if (function_matches.empty()) {
		return nullptr;
	}
	const Expression *first_produced = function_matches.front().produced_expr;
	for (const auto &candidate : function_matches) {
		if (!ExpressionsSemanticallyEqual(candidate.produced_expr, first_produced)) {
			return nullptr;
		}
	}
	return std::move(function_matches.front().replacement);
}

std::unique_ptr<Expression>
RewriteAggregateRefs(
	const Expression *expression,
	const std::vector<const PhysicalOperator *> &sources,
	bool &changed)
{
	if (expression == nullptr) {
		return nullptr;
	}
	switch (expression->type) {
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *aggregate = static_cast<const BoundAggregateExpression *>(expression);
			if (auto rewritten = RewriteAggregateExprToProducedColumn(aggregate, sources)) {
				changed = true;
				return rewritten;
			}
			auto clone = aggregate->CloneHeader();
			bool child_changed = false;
			for (const auto &child : aggregate->children) {
				clone->children.push_back(RewriteAggregateRefs(child.get(), sources, child_changed));
			}
			if (aggregate->filter_expr) {
				clone->filter_expr = RewriteAggregateRefs(aggregate->filter_expr.get(), sources, child_changed);
			}
			clone->order_by.reserve(aggregate->order_by.size());
			for (const auto &ok : aggregate->order_by) {
				clone->order_by.push_back(AggregateOrderKey{
					RewriteAggregateRefs(ok.expr.get(), sources, child_changed),
					ok.ascending,
					ok.nulls_first,
					ok.collation_tag});
			}
			for (const auto &da : aggregate->direct_args) {
				clone->direct_args.push_back(RewriteAggregateRefs(da.get(), sources, child_changed));
			}
			if (child_changed) {
				changed = true;
				return clone;
			}
			return expression->Copy();
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *function = static_cast<const BoundFunctionExpression *>(expression);
			auto clone = function->CloneHeader();
			bool child_changed = false;
			for (const auto &child : function->children) {
				clone->children.push_back(RewriteAggregateRefs(child.get(), sources, child_changed));
			}
			if (function->filter_expr) {
				clone->filter_expr = RewriteAggregateRefs(function->filter_expr.get(), sources, child_changed);
			}
			if (child_changed) {
				changed = true;
				return clone;
			}
			return expression->Copy();
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
			auto clone = std::make_unique<BoundConjunctionExpression>(conjunction->conjunction_kind);
			clone->return_type = conjunction->return_type;
			bool child_changed = false;
			for (const auto &child : conjunction->children) {
				clone->children.push_back(RewriteAggregateRefs(child.get(), sources, child_changed));
			}
			if (child_changed) {
				changed = true;
				return clone;
			}
			return expression->Copy();
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expression);
			auto clone = std::make_unique<BoundCaseExpression>(c->return_type);
			clone->case_checks.reserve(c->case_checks.size());
			bool child_changed = false;
			for (const auto &chk : c->case_checks) {
				CaseCheck cc;
				cc.when_expr = RewriteAggregateRefs(chk.when_expr.get(), sources, child_changed);
				cc.then_expr = RewriteAggregateRefs(chk.then_expr.get(), sources, child_changed);
				clone->case_checks.push_back(std::move(cc));
			}
			if (c->else_expr) {
				clone->else_expr = RewriteAggregateRefs(c->else_expr.get(), sources, child_changed);
			}
			if (child_changed) {
				changed = true;
				return clone;
			}
			return expression->Copy();
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expression);
			bool child_changed = false;
			auto inner = RewriteAggregateRefs(cast->child.get(), sources, child_changed);
			if (child_changed) {
				changed = true;
				return std::make_unique<BoundCastExpression>(
					std::move(inner), cast->return_type, cast->bound_fn, cast->try_cast);
			}
			return expression->Copy();
		}
		default:
			return expression->Copy();
	}
}

}  // namespace

void
CanonicalizeAggregateRefs(
	PhysicalOperator &owner,
	std::vector<Expression *> &expressions,
	const std::vector<const PhysicalOperator *> &sources)
{
	owner.expression_storage.reserve(owner.expression_storage.size() + expressions.size());
	for (Expression *&expression : expressions) {
		bool changed = false;
		auto rewritten = RewriteAggregateRefs(expression, sources, changed);
		if (!changed || !rewritten) {
			continue;
		}
		owner.expression_storage.push_back(std::move(rewritten));
		expression = owner.expression_storage.back().get();
	}
}

void
CanonicalizePhysicalPlanAggregates(PhysicalOperator &op)
{
	for (auto &child : op.children) {
		if (child != nullptr) {
			CanonicalizePhysicalPlanAggregates(*child);
		}
	}

	switch (op.type) {
		case PhysicalOperatorType::PROJECTION: {
			auto &projection = static_cast<PhysicalProjection &>(op);
			if (projection.children.size() == 1 && projection.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, projection.select_list, {projection.children[0].get()});
			}
			return;
		}
		case PhysicalOperatorType::FILTER: {
			auto &filter = static_cast<PhysicalFilter &>(op);
			if (filter.children.size() == 1 && filter.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, filter.expressions, {filter.children[0].get()});
			}
			return;
		}
		case PhysicalOperatorType::DISTINCT: {
			auto &distinct = static_cast<PhysicalDistinct &>(op);
			if (distinct.children.size() == 1 && distinct.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, distinct.expressions, {distinct.children[0].get()});
			}
			return;
		}
		case PhysicalOperatorType::EXPAND_ROWS: {
			auto &expand = static_cast<PhysicalExpandRows &>(op);
			if (expand.repeat_count != nullptr &&
				expand.children.size() == 1 && expand.children[0] != nullptr) {
				std::vector<Expression *> rvec{expand.repeat_count};
				CanonicalizeAggregateRefs(op, rvec, {expand.children[0].get()});
				expand.repeat_count = rvec[0];
			}
			return;
		}
		case PhysicalOperatorType::WINDOW: {
			auto &window = static_cast<PhysicalWindow &>(op);
			if (window.children.size() == 1 && window.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, window.partitions, {window.children[0].get()});
				CanonicalizeAggregateRefs(op, window.orders, {window.children[0].get()});
				for (auto &pw : window.window_exprs) {
					CanonicalizeAggregateRefs(op, pw.args, {window.children[0].get()});
					if (pw.filter_expr != nullptr) {
						std::vector<Expression *> fvec{pw.filter_expr};
						CanonicalizeAggregateRefs(op, fvec, {window.children[0].get()});
						pw.filter_expr = fvec[0];
					}
				}
			}
			return;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			auto &join = static_cast<PhysicalHashJoin &>(op);
			if (join.children.size() == 2 && join.children[0] != nullptr && join.children[1] != nullptr) {
				CanonicalizeAggregateRefs(op, join.conditions, {join.children[0].get(), join.children[1].get()});
			}
			return;
		}
		case PhysicalOperatorType::ORDER_BY: {
			auto &order = static_cast<PhysicalOrderBy &>(op);
			if (order.children.size() == 1 && order.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, order.orders, {order.children[0].get()});
			}
			return;
		}
		default:
			return;
	}
}

}  // namespace yaap
