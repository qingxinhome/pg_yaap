#include "optimizer/planner/lowering/dependent_join_preparation.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/planner/decorrelation/decorrelate_internal.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

namespace {

void
HoistOuterOnlyFiltersFromSpine(LogicalOperator *op,
							   const std::set<size_t> &exposed_left_tables,
							   std::vector<std::unique_ptr<Expression>> &hoisted)
{
	if (!op || exposed_left_tables.empty()) {
		return;
	}
	auto extract_from_list = [&](std::vector<std::unique_ptr<Expression>> &exprs) {
		SplitConjunctionList(exprs);
		std::vector<std::unique_ptr<Expression>> kept;
		kept.reserve(exprs.size());
		for (auto &e : exprs) {
			if (e &&
				ExpressionReferencesAnyAllowedTable(e.get(), exposed_left_tables) &&
				ExpressionReferencesOnlyAllowedTables(e.get(), exposed_left_tables) &&
				IsGuaranteedNonThrowingOptimizerExpr(e.get())) {
				hoisted.push_back(std::move(e));
			} else {
				kept.push_back(std::move(e));
			}
		}
		if (kept.empty() && op->type == LogicalOperatorType::LOGICAL_FILTER) {
			kept.push_back(std::make_unique<BoundConstantExpression>(core::Value::Boolean(true)));
		}
		exprs = std::move(kept);
	};

	switch (op->type) {
		case LogicalOperatorType::LOGICAL_FILTER:
			extract_from_list(static_cast<LogicalFilter *>(op)->expressions);
			if (op->children.size() == 1) {
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(), exposed_left_tables, hoisted);
			}
			return;
		case LogicalOperatorType::LOGICAL_GET:
			extract_from_list(static_cast<LogicalGet *>(op)->filters);
			return;
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
			if (op->children.size() == 1) {
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(), exposed_left_tables, hoisted);
			}
			return;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			if (!lim->limit_with_ties && op->children.size() == 1) {
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(), exposed_left_tables, hoisted);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			if (op->children.size() == 2) {
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(), exposed_left_tables, hoisted);
				HoistOuterOnlyFiltersFromSpine(op->children[1].get(), exposed_left_tables, hoisted);
			}
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			if (j->join_type == JOIN_INNER && !j->null_aware_mark && op->children.size() == 2) {
				extract_from_list(j->conditions);
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(), exposed_left_tables, hoisted);
				HoistOuterOnlyFiltersFromSpine(op->children[1].get(), exposed_left_tables, hoisted);
			} else if ((j->join_type == JOIN_LEFT || j->join_type == JOIN_SEMI ||
						j->join_type == JOIN_ANTI || j->join_type == JOIN_SINGLE ||
						j->join_type == JOIN_MARK) &&
					   op->children.size() == 2) {
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(), exposed_left_tables, hoisted);
			}
			return;
		}
		default:
			return;
	}
}

void
HoistUncorrelatedSingleJoinsFromSpine(std::unique_ptr<LogicalOperator> &node,
									  const std::set<size_t> &outer_tables,
									  std::vector<std::unique_ptr<LogicalOperator>> &hoisted_singles)
{
	if (!node) return;
	switch (node->type) {
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
			if (node->children.size() == 1) {
				HoistUncorrelatedSingleJoinsFromSpine(node->children[0], outer_tables, hoisted_singles);
			}
			return;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(node.get());
			if (!lim->limit_with_ties && node->children.size() == 1) {
				HoistUncorrelatedSingleJoinsFromSpine(node->children[0], outer_tables, hoisted_singles);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(node.get());
			if (node->children.size() != 2 || !node->children[0] || !node->children[1]) {
				return;
			}
			if (j->join_type == JOIN_SINGLE && !j->dependent && !j->has_mark_index && j->conditions.empty()) {
				HoistUncorrelatedSingleJoinsFromSpine(node->children[0], outer_tables, hoisted_singles);
				std::set<size_t> forbidden = outer_tables;
				CollectExposedOutputTables(node->children[0].get(), forbidden);
				if (!SubtreeReferencesAnyTable(node->children[1].get(), forbidden) &&
					IsSubplanProvablyAtMostOneRow(node->children[1].get()) &&
					IsSubplanGuaranteedNonThrowing(node->children[1].get(), true)) {
					auto left_child = std::move(node->children[0]);
					auto single_shell = std::move(node);
					node = std::move(left_child);
					hoisted_singles.push_back(std::move(single_shell));
				}
				return;
			}
			if (j->join_type == JOIN_INNER && !j->dependent && !j->null_aware_mark) {
				HoistUncorrelatedSingleJoinsFromSpine(node->children[0], outer_tables, hoisted_singles);
				HoistUncorrelatedSingleJoinsFromSpine(node->children[1], outer_tables, hoisted_singles);
			}
			return;
		}
		default:
			return;
	}
}

void
CollectSubtreeReferencedTables(const LogicalOperator *op, std::set<size_t> &tables)
{
	if (!op) return;
	std::set<BindingKey> bindings;
	CollectSubtreeBindings(op, bindings);
	for (const auto &bk : bindings) {
		tables.insert(bk.first);
	}
}

void
StripSemiAntiMarkRedundantDistinct(std::unique_ptr<LogicalOperator> &right_child,
								   const std::vector<std::unique_ptr<Expression>> &join_conditions,
								   bool &changed)
{
	std::set<BindingKey> required_bindings;
	for (const auto &cond : join_conditions) {
		CollectExpressionBindings(cond.get(), required_bindings);
	}
	std::unique_ptr<LogicalOperator> *slot = &right_child;
	while (*slot && (*slot)->children.size() == 1 && (*slot)->children[0]) {
		if ((*slot)->type == LogicalOperatorType::LOGICAL_PROJECTION) {
			const auto *proj = static_cast<const LogicalProjection *>(slot->get());
			for (const auto &e : proj->expressions) {
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get())) return;
			}
			std::set<BindingKey> next_required;
			for (const auto &bk : required_bindings) {
				if (bk.first == proj->table_index.index) {
					if (bk.second < proj->expressions.size()) {
						CollectExpressionBindings(proj->expressions[bk.second].get(), next_required);
					}
				} else {
					next_required.insert(bk);
				}
			}
			required_bindings = std::move(next_required);
			slot = &(*slot)->children[0];
			continue;
		}
		if ((*slot)->type == LogicalOperatorType::LOGICAL_FILTER) {
			const auto *flt = static_cast<const LogicalFilter *>(slot->get());
			for (const auto &e : flt->expressions) {
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get())) return;
				CollectExpressionBindings(e.get(), required_bindings);
			}
			slot = &(*slot)->children[0];
			continue;
		}
		if ((*slot)->type == LogicalOperatorType::LOGICAL_ORDER) {
			const auto *ord = static_cast<const LogicalOrder *>(slot->get());
			for (const auto &o : ord->orders) {
				if (!IsGuaranteedNonThrowingOptimizerExpr(o.expression.get())) return;
			}
			slot = &(*slot)->children[0];
			continue;
		}
		if ((*slot)->type == LogicalOperatorType::LOGICAL_DISTINCT) {
			auto *dist = static_cast<LogicalDistinct *>(slot->get());
			std::set<BindingKey> distinct_col_keys;
			for (const auto &e : dist->expressions) {
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get())) return;
				if (e && e->type == ExpressionType::BOUND_COLUMN_REF) {
					const auto *cr = static_cast<const BoundColumnRefExpression *>(e.get());
					distinct_col_keys.insert(ToBindingKey(cr->binding));
				}
			}
			if (!dist->expressions.empty() && !required_bindings.empty()) {
				std::set<size_t> child_tables;
				CollectExposedOutputTables(dist->children[0].get(), child_tables);
				for (const auto &req : required_bindings) {
					if (child_tables.count(req.first) > 0 && distinct_col_keys.count(req) == 0) {
						return;
					}
				}
			}
			*slot = std::move(dist->children[0]);
			changed = true;
			continue;
		}
		break;
	}
}

void
StripSemiAntiMarkRedundantLimit(std::unique_ptr<LogicalOperator> &right_child,
								bool can_strip_positive_limit,
								bool &changed)
{
	std::unique_ptr<LogicalOperator> *slot = &right_child;
	while (*slot && (*slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		   (*slot)->children.size() == 1) {
		const auto *proj = static_cast<const LogicalProjection *>(slot->get());
		for (const auto &e : proj->expressions) {
			if (!IsGuaranteedNonThrowingOptimizerExpr(e.get())) {
				return;
			}
		}
		slot = &(*slot)->children[0];
	}
	if (!*slot || (*slot)->type != LogicalOperatorType::LOGICAL_LIMIT ||
		(*slot)->children.size() != 1 || !(*slot)->children[0]) {
		return;
	}
	auto *lim = static_cast<LogicalLimit *>(slot->get());
	if (lim->limit_with_ties || !IsZeroOrNullOffsetExpr(lim->limit_offset.get())) {
		return;
	}
	if (!lim->limit_count ||
		(lim->limit_count->type == ExpressionType::BOUND_CONSTANT &&
		 static_cast<const BoundConstantExpression *>(lim->limit_count.get())->IsNull() &&
		 !IsParamConstant(static_cast<const BoundConstantExpression *>(lim->limit_count.get())))) {
		*slot = std::move(lim->children[0]);
		changed = true;
		return;
	}
	int64_t cnt = -1;
	if (!TryExtractConstNonNegInt64(lim->limit_count.get(), cnt)) {
		return;
	}
	if (cnt >= 1 && can_strip_positive_limit &&
		IsSubplanGuaranteedNonThrowing(lim->children[0].get(), true)) {
		*slot = std::move(lim->children[0]);
		changed = true;
	} else if (cnt == 0) {
		auto flt = std::make_unique<LogicalFilter>();
		flt->estimated_cardinality = 0;
		flt->expressions.push_back(
			std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
		flt->children.push_back(std::move(lim->children[0]));
		*slot = std::move(flt);
		changed = true;
	}
}

void
BoundUnusedDuplicateInsensitiveBranches(std::unique_ptr<LogicalOperator> &node,
										const std::set<size_t> &required_tables_above,
										const std::set<size_t> &correlated_outer_tables,
										bool &changed)
{
	if (!node) return;
	switch (node->type) {
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			if (node->children.size() != 1 || !node->children[0]) return;
			auto *proj = static_cast<LogicalProjection *>(node.get());
			std::set<size_t> child_req;
			for (size_t t : required_tables_above) {
				if (t != proj->table_index.index) {
					child_req.insert(t);
				}
			}
			if (required_tables_above.count(proj->table_index.index) > 0) {
				for (const auto &e : proj->expressions) {
					CollectReferencedTables(e.get(), child_req);
				}
			}
			BoundUnusedDuplicateInsensitiveBranches(
				node->children[0], child_req, correlated_outer_tables, changed);
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			if (node->children.size() != 1 || !node->children[0]) return;
			std::set<size_t> child_req = required_tables_above;
			for (const auto &e : static_cast<LogicalFilter *>(node.get())->expressions) {
				CollectReferencedTables(e.get(), child_req);
			}
			BoundUnusedDuplicateInsensitiveBranches(
				node->children[0], child_req, correlated_outer_tables, changed);
			return;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			if (node->children.size() != 1 || !node->children[0]) return;
			std::set<size_t> child_req = required_tables_above;
			const auto *dist = static_cast<const LogicalDistinct *>(node.get());
			if (dist->expressions.empty()) {
				CollectExposedOutputTables(node->children[0].get(), child_req);
			} else {
				for (const auto &e : dist->expressions) {
					CollectReferencedTables(e.get(), child_req);
				}
			}
			BoundUnusedDuplicateInsensitiveBranches(
				node->children[0], child_req, correlated_outer_tables, changed);
			return;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			if (node->children.size() != 1 || !node->children[0]) return;
			std::set<size_t> child_req = required_tables_above;
			for (const auto &o : static_cast<LogicalOrder *>(node.get())->orders) {
				CollectReferencedTables(o.expression.get(), child_req);
			}
			BoundUnusedDuplicateInsensitiveBranches(
				node->children[0], child_req, correlated_outer_tables, changed);
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			if (node->children.size() != 2 || !node->children[0] || !node->children[1]) return;
			auto bound_or_recurse_side = [&](std::unique_ptr<LogicalOperator> &side,
											 const std::set<size_t> &side_needed,
											 const std::set<size_t> &side_corr_outer) {
				if (side_needed.empty() &&
					!IsSubplanProvablyAtMostOneRow(side.get()) &&
					!SubtreeContainsDelimGet(side.get()) &&
					!SubtreeReferencesAnyTable(side.get(), side_corr_outer) &&
					IsSubplanGuaranteedNonThrowing(side.get(), true)) {
					auto lim = std::make_unique<LogicalLimit>();
					lim->limit_count = std::make_unique<BoundConstantExpression>(
						core::Value::Bigint(1));
					lim->estimated_cardinality = side->estimated_cardinality > 0 ? 1 : 0;
					lim->children.push_back(std::move(side));
					side = std::move(lim);
					changed = true;
				} else {
					BoundUnusedDuplicateInsensitiveBranches(
						side, side_needed, side_corr_outer, changed);
				}
			};
			std::set<size_t> needed = required_tables_above;
			std::set<size_t> left_tables;
			CollectExposedOutputTables(node->children[0].get(), left_tables);
			std::set<size_t> right_corr_outer = correlated_outer_tables;
			if (node->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
				auto *j = static_cast<LogicalComparisonJoin *>(node.get());
				if (j->null_aware_mark) return;
				for (const auto &c : j->conditions) {
					CollectReferencedTables(c.get(), needed);
				}
				if (j->dependent ||
					node->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
					right_corr_outer.insert(left_tables.begin(), left_tables.end());
					std::set<size_t> rhs_refs;
					CollectSubtreeReferencedTables(node->children[1].get(), rhs_refs);
					for (size_t t : rhs_refs) {
						if (left_tables.count(t) > 0) needed.insert(t);
					}
					if (node->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
						node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
						for (const auto &cb : static_cast<const LogicalDependentJoin *>(node.get())->correlated_columns) {
							if (left_tables.count(cb.table_index.index) > 0) {
								needed.insert(cb.table_index.index);
							}
						}
					}
				}
				if (j->join_type == JOIN_SINGLE && !j->has_mark_index) {
					std::set<size_t> left_needed;
					for (size_t t : left_tables) {
						if (needed.count(t) > 0) left_needed.insert(t);
					}
					bound_or_recurse_side(node->children[0], left_needed, correlated_outer_tables);
					return;
				}
				if (j->join_type == JOIN_SEMI || j->join_type == JOIN_ANTI) {
					std::set<size_t> left_needed;
					for (size_t t : left_tables) {
						if (needed.count(t) > 0) left_needed.insert(t);
					}
					std::set<size_t> right_tables;
					CollectExposedOutputTables(node->children[1].get(), right_tables);
					std::set<size_t> right_needed;
					for (size_t t : right_tables) {
						if (needed.count(t) > 0) right_needed.insert(t);
					}
					bound_or_recurse_side(node->children[0], left_needed, correlated_outer_tables);
					bound_or_recurse_side(node->children[1], right_needed, right_corr_outer);
					return;
				}
				if (j->join_type != JOIN_INNER) return;
			}
			for (size_t s = 0; s < 2; ++s) {
				std::set<size_t> side_tables;
				if (s == 0) {
					side_tables = left_tables;
				} else {
					CollectExposedOutputTables(node->children[1].get(), side_tables);
				}
				std::set<size_t> side_needed;
				for (size_t t : side_tables) {
					if (needed.count(t) > 0) side_needed.insert(t);
				}
				bound_or_recurse_side(
					node->children[s],
					side_needed,
					s == 1 ? right_corr_outer : correlated_outer_tables);
			}
			return;
		}
		default:
			return;
	}
}

void
LiftOuterPassThroughProjectionsFromSpine(LogicalOperator *op,
										 const std::set<size_t> &exposed_left_tables,
										 const std::set<BindingKey> &pinned_above,
										 std::map<BindingKey, ColumnBinding> &global_replacements,
										 std::map<BindingKey, ColumnBinding> &local_replacements,
										 bool &changed)
{
	if (!op || exposed_left_tables.empty()) return;
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *proj = static_cast<LogicalProjection *>(op);
			for (size_t p = 0; p < proj->expressions.size(); ++p) {
				const BindingKey pkey{proj->table_index.index, p};
				if (pinned_above.count(pkey) > 0 || !proj->expressions[p] ||
					proj->expressions[p]->type != ExpressionType::BOUND_COLUMN_REF) {
					continue;
				}
				const auto *cr = static_cast<const BoundColumnRefExpression *>(proj->expressions[p].get());
				ColumnBinding target = cr->binding;
				auto rit = global_replacements.find(ToBindingKey(target));
				while (rit != global_replacements.end()) {
					target = rit->second;
					rit = global_replacements.find(ToBindingKey(target));
				}
				if (exposed_left_tables.count(target.table_index.index) == 0) {
					continue;
				}
				global_replacements[pkey] = target;
				local_replacements[pkey] = target;
				proj->expressions[p] = std::make_unique<BoundConstantExpression>(
					core::Value::Null(cr->return_type));
				if (p < proj->output_semantic_keys.size()) {
					proj->output_semantic_keys[p].clear();
				}
				changed = true;
			}
			if (op->children.size() == 1) {
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, pinned_above,
					global_replacements, local_replacements, changed);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER:
			if (op->children.size() == 1) {
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, pinned_above,
					global_replacements, local_replacements, changed);
			}
			return;
		case LogicalOperatorType::LOGICAL_ORDER:
			if (op->children.size() == 1) {
				std::set<BindingKey> child_pinned = pinned_above;
				for (const auto &o : static_cast<const LogicalOrder *>(op)->orders) {
					CollectExpressionBindings(o.expression.get(), child_pinned);
				}
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, child_pinned,
					global_replacements, local_replacements, changed);
			}
			return;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			if (!lim->limit_with_ties && op->children.size() == 1) {
				std::set<BindingKey> child_pinned = pinned_above;
				CollectExpressionBindings(lim->limit_count.get(), child_pinned);
				CollectExpressionBindings(lim->limit_offset.get(), child_pinned);
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, child_pinned,
					global_replacements, local_replacements, changed);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			if (op->children.size() == 2) {
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, pinned_above,
					global_replacements, local_replacements, changed);
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[1].get(), exposed_left_tables, pinned_above,
					global_replacements, local_replacements, changed);
			}
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			if (j->dependent || op->children.size() != 2) return;
			if (j->join_type == JOIN_INNER && !j->null_aware_mark) {
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, pinned_above,
					global_replacements, local_replacements, changed);
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[1].get(), exposed_left_tables, pinned_above,
					global_replacements, local_replacements, changed);
			} else if (j->join_type == JOIN_LEFT || j->join_type == JOIN_SEMI ||
					   j->join_type == JOIN_ANTI || j->join_type == JOIN_SINGLE ||
					   j->join_type == JOIN_MARK) {
				std::set<BindingKey> child_pinned = pinned_above;
				for (const auto &cond : j->conditions) {
					CollectExpressionBindings(cond.get(), child_pinned);
				}
				CollectSubtreeBindings(op->children[1].get(), child_pinned);
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, child_pinned,
					global_replacements, local_replacements, changed);
			}
			return;
		}
		default:
			return;
	}
}

}  // namespace

void
BoundAllSemiAntiMarkUnusedBranches(std::unique_ptr<LogicalOperator> &plan, bool &changed)
{
	if (!plan) return;
	for (auto &ch : plan->children) {
		BoundAllSemiAntiMarkUnusedBranches(ch, changed);
	}
	if ((plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
		plan->children.size() == 2 && plan->children[0] && plan->children[1]) {
		auto *j = static_cast<LogicalComparisonJoin *>(plan.get());
		if ((j->join_type == JOIN_SEMI || j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK) &&
			!j->null_aware_mark) {
			std::set<size_t> cond_req;
			for (const auto &c : j->conditions) {
				CollectReferencedTables(c.get(), cond_req);
			}
			std::set<size_t> outer_tables;
			if (j->dependent || plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
				CollectExposedOutputTables(plan->children[0].get(), outer_tables);
			}
			BoundUnusedDuplicateInsensitiveBranches(
				plan->children[1], cond_req, outer_tables, changed);
		}
	}
}

void
PrepareDependentJoinsForDecorrelation(std::unique_ptr<LogicalOperator> &plan,
									  const std::set<size_t> &ancestor_outer_tables,
									  std::map<BindingKey, ColumnBinding> &replacements,
									  bool &changed)
{
	if (!plan) {
		return;
	}
	if ((plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
		plan->children.size() == 2 && plan->children[0] && plan->children[1]) {
		PrepareDependentJoinsForDecorrelation(
			plan->children[0], ancestor_outer_tables, replacements, changed);
		std::set<size_t> child_outer_tables = ancestor_outer_tables;
		CollectExposedOutputTables(plan->children[0].get(), child_outer_tables);
		PrepareDependentJoinsForDecorrelation(
			plan->children[1], child_outer_tables, replacements, changed);
	} else {
		for (auto &ch : plan->children) {
			PrepareDependentJoinsForDecorrelation(ch, ancestor_outer_tables, replacements, changed);
		}
	}

	if ((plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		 plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
		plan->children.size() != 2 || !plan->children[0] || !plan->children[1]) {
		return;
	}

	auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
	if ((join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI || join->join_type == JOIN_MARK) &&
		!join->null_aware_mark) {
		StripSemiAntiMarkRedundantLimit(plan->children[1], join->conditions.empty(), changed);
		StripSemiAntiMarkRedundantDistinct(plan->children[1], join->conditions, changed);
		if ((join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI) &&
			IsSubtreeStaticallyEmpty(plan->children[1].get(), false) &&
			IsSubplanGuaranteedNonThrowing(plan->children[1].get(), true)) {
			if (join->join_type == JOIN_SEMI) {
				auto flt = std::make_unique<LogicalFilter>();
				flt->estimated_cardinality = 0;
				flt->expressions.push_back(
					std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
				flt->children.push_back(std::move(plan->children[0]));
				plan = std::move(flt);
			} else {
				plan = std::move(plan->children[0]);
			}
			changed = true;
			return;
		}
	}

	if (plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN || !join->dependent) {
		return;
	}
	auto *dependent_join = static_cast<LogicalDependentJoin *>(plan.get());
	std::set<size_t> exposed_left_tables;
	CollectExposedOutputTables(plan->children[0].get(), exposed_left_tables);
	std::set<size_t> hoistable_outer_tables = ancestor_outer_tables;
	hoistable_outer_tables.insert(exposed_left_tables.begin(), exposed_left_tables.end());
	if (hoistable_outer_tables.empty()) {
		return;
	}

	const bool has_top_ungrouped_agg =
		(decorrelate_detail::FindTopUngroupedAggregate(plan->children[1].get(), nullptr) != nullptr);

	if (!has_top_ungrouped_agg && !join->null_aware_mark &&
		(join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI)) {
		std::vector<std::unique_ptr<Expression>> hoisted;
		HoistOuterOnlyFiltersFromSpine(plan->children[1].get(), hoistable_outer_tables, hoisted);
		if (!hoisted.empty()) {
			auto left_flt = std::make_unique<LogicalFilter>();
			left_flt->estimated_cardinality = plan->children[0]->estimated_cardinality;
			left_flt->expressions = std::move(hoisted);
			left_flt->children.push_back(std::move(plan->children[0]));
			plan->children[0] = std::move(left_flt);
			changed = true;
		}
	}

	if (!has_top_ungrouped_agg && join->join_type == JOIN_INNER) {
		std::vector<std::unique_ptr<LogicalOperator>> hoisted_singles;
		HoistUncorrelatedSingleJoinsFromSpine(plan->children[1], hoistable_outer_tables, hoisted_singles);
		if (!hoisted_singles.empty()) {
			for (auto &single_op : hoisted_singles) {
				CollectExposedOutputTables(single_op->children[1].get(), exposed_left_tables);
				CollectExposedOutputTables(single_op->children[1].get(), hoistable_outer_tables);
				single_op->estimated_cardinality = plan->children[0]->estimated_cardinality;
				single_op->children[0] = std::move(plan->children[0]);
				plan->children[0] = std::move(single_op);
			}
			changed = true;
		}
	}

	if (!has_top_ungrouped_agg && !join->null_aware_mark &&
		(join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI ||
		 join->join_type == JOIN_ANTI || join->join_type == JOIN_MARK)) {
		std::set<BindingKey> pinned_above;
		std::map<BindingKey, ColumnBinding> local_replacements;
		const std::set<size_t> &lift_tables =
			(join->join_type == JOIN_INNER) ? exposed_left_tables : hoistable_outer_tables;
		LiftOuterPassThroughProjectionsFromSpine(
			plan->children[1].get(), lift_tables, pinned_above,
			replacements, local_replacements, changed);
		if (!local_replacements.empty()) {
			RemapPlanColumnBindings(plan->children[1].get(), local_replacements);
		}
	}

	if (!replacements.empty()) {
		for (auto &cond : join->conditions) {
			RemapExpressionBindings(cond.get(), replacements);
		}
	}

	if ((join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI || join->join_type == JOIN_MARK) &&
		!join->null_aware_mark) {
		std::set<size_t> cond_req;
		for (const auto &c : join->conditions) {
			CollectReferencedTables(c.get(), cond_req);
		}
		BoundUnusedDuplicateInsensitiveBranches(
			plan->children[1], cond_req, hoistable_outer_tables, changed);
	}

	if (!dependent_join->has_branch_guard &&
		join->join_type != JOIN_MARK &&
		!SubtreeReferencesAnyTable(plan->children[1].get(), exposed_left_tables)) {
		join->dependent = false;
		dependent_join->perform_delim = false;
		dependent_join->correlated_columns.clear();
		if (join->join_type == JOIN_INNER && join->conditions.empty()) {
			auto cp = std::make_unique<LogicalCrossProduct>();
			cp->estimated_cardinality = SaturatingCardinalityMul(
				std::max<size_t>(1, plan->children[0]->estimated_cardinality),
				std::max<size_t>(1, plan->children[1]->estimated_cardinality));
			cp->children.push_back(std::move(plan->children[0]));
			cp->children.push_back(std::move(plan->children[1]));
			plan = std::move(cp);
		} else {
			plan->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
		}
		changed = true;
	}
}

}  // namespace yaap
