#include "optimizer/planner/lowering/dependent_join_preparation.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/planner/decorrelation/decorrelate_internal.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rewrite/semi_join_simplification.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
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
		if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
			plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
			static_cast<const LogicalComparisonJoin *>(plan.get())->dependent) {
			CollectExposedOutputTables(plan->children[0].get(), child_outer_tables);
		}
		PrepareDependentJoinsForDecorrelation(
			plan->children[1], child_outer_tables, replacements, changed);
	} else {
		for (auto &ch : plan->children) {
			PrepareDependentJoinsForDecorrelation(ch, ancestor_outer_tables, replacements, changed);
		}
	}

	if (plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->children.size() != 2 || !plan->children[0] || !plan->children[1]) {
		return;
	}

	auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
	if (!join->dependent) {
		return;
	}

	if (SimplifySemiAntiMarkJoinNode(plan)) {
		changed = true;
		if (!plan || plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
			return;
		}
		join = static_cast<LogicalComparisonJoin *>(plan.get());
		if (!join->dependent) {
			return;
		}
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

	BoundSemiAntiMarkUnusedBranchesOnNode(plan, hoistable_outer_tables, changed);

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
