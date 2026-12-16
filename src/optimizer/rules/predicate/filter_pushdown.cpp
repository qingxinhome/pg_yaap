#include "optimizer/rules/predicate/filter_pushdown.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rewrite/mark_join_normalization.hpp"
#include "optimizer/rules/predicate/empty_result_propagation.hpp"
#include "optimizer/rules/predicate/predicate_ordering.hpp"
#include "optimizer/rules/predicate/predicate_propagation.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <utility>

namespace yaap {

namespace {

bool
IsSafeSetopPushFilter(const Expression *expr)
{
	if (!expr || ExprMayThrow(expr))
		return false;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		for (const auto &ch : conj->children)
		{
			if (!IsSafeSetopPushFilter(ch.get()))
				return false;
		}
		return !conj->children.empty();
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->winref != 0 || fn->filter_expr != nullptr)
		return false;
	auto is_leaf_col_or_const = [](const Expression *op) -> bool {
		if (!op)
			return false;
		if (op->type == ExpressionType::BOUND_CONSTANT)
			return true;
		if (op->type == ExpressionType::BOUND_COLUMN_REF)
		{
			const auto &lt = op->return_type;
			if (lt.IsStringLike() && !lt.SupportsByteHashEq())
				return false;
			return true;
		}
		return false;
	};
	if (fn->children.size() == 1 &&
		(fn->function_name == "is_null" || fn->function_name == "is_not_null"))
	{
		return is_leaf_col_or_const(fn->children[0].get());
	}
	if (fn->children.size() == 2 &&
		(fn->function_name == "=" || fn->function_name == "<>" || fn->function_name == "!=" ||
		 fn->function_name == "<" || fn->function_name == "<=" ||
		 fn->function_name == ">" || fn->function_name == ">="))
	{
		return is_leaf_col_or_const(fn->children[0].get()) &&
			   is_leaf_col_or_const(fn->children[1].get());
	}
	return false;
}

bool
IsBranchStaticallyFalse(const LogicalOperator *branch,
						const std::vector<std::unique_ptr<Expression>> &branch_filters)
{
	if (!branch || branch_filters.empty())
		return false;
	for (const auto &f : branch_filters)
	{
		if (IsExpressionStaticallyFalse(f.get()))
			return true;
	}
	while (branch)
	{
		if (branch->type == LogicalOperatorType::LOGICAL_FILTER ||
			branch->type == LogicalOperatorType::LOGICAL_ORDER ||
			branch->type == LogicalOperatorType::LOGICAL_DISTINCT ||
			branch->type == LogicalOperatorType::LOGICAL_LIMIT ||
			branch->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS)
		{
			if (branch->children.size() != 1)
				return false;
			branch = branch->children[0].get();
			continue;
		}
		if (branch->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE)
		{
			if (branch->children.size() != 2)
				return false;
			branch = branch->children[1].get();
			continue;
		}
		if (branch->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE)
		{
			if (branch->children.size() != 3)
				return false;
			branch = branch->children[2].get();
			continue;
		}
		break;
	}
	if (!branch)
		return false;
	if (branch->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		const auto *proj = static_cast<const LogicalProjection *>(branch);
		std::map<BindingKey, Expression *> replacements;
		for (size_t i = 0; i < proj->expressions.size(); ++i)
			replacements.emplace(BindingKey{proj->table_index.index, i}, proj->expressions[i].get());
		for (const auto &f : branch_filters)
		{
			if (CanRewriteProjectionFilter(f.get(), replacements))
			{
				auto rewritten = CloneExpressionWithExpressionReplacements(f.get(), replacements);
				if (IsExpressionStaticallyFalse(rewritten.get()))
					return true;
			}
		}
		return false;
	}
	if (branch->type == LogicalOperatorType::LOGICAL_SET_OPERATION)
	{
		const auto *sub = static_cast<const LogicalSetOperation *>(branch);
		if (sub->setop_type != SetOperationType::UNION || !sub->all ||
			sub->children.size() != 2 || !sub->children[0] || !sub->children[1])
		{
			return false;
		}
		const size_t ncols = sub->output_names.size();
		for (size_t b = 0; b < 2; ++b)
		{
			std::vector<ColumnBinding> child_bindings;
			std::vector<std::string> child_names;
			std::vector<core::LogicalType> child_types;
			if (!TryExtractBranchOutputs(
					sub->children[b].get(), ncols, child_bindings, child_names, &child_types))
			{
				return false;
			}
			std::vector<std::unique_ptr<BoundColumnRefExpression>> refs;
			std::map<BindingKey, Expression *> replacements;
			refs.reserve(ncols);
			for (size_t i = 0; i < ncols; ++i)
			{
				refs.push_back(std::make_unique<BoundColumnRefExpression>(
					child_bindings[i],
					"setop_branch",
					child_names[i],
					i < child_types.size() ? child_types[i] : core::LogicalType::Invalid()));
				replacements.emplace(BindingKey{sub->table_index.index, i}, refs.back().get());
			}
			std::vector<std::unique_ptr<Expression>> child_filters;
			child_filters.reserve(branch_filters.size());
			for (const auto &f : branch_filters)
			{
				child_filters.push_back(
					CloneExpressionWithExpressionReplacements(f.get(), replacements));
			}
			if (!IsBranchStaticallyFalse(sub->children[b].get(), child_filters))
				return false;
		}
		return true;
	}
	return false;
}

void
SplitFiltersByChildTables(std::vector<std::unique_ptr<Expression>> &expressions,
						  const std::set<size_t> &left_tables,
						  const std::set<size_t> &right_tables,
						  bool route_non_left_to_right,
						  std::vector<std::unique_ptr<Expression>> &keep_filters,
						  std::vector<std::unique_ptr<Expression>> &left_filters,
						  std::vector<std::unique_ptr<Expression>> &right_filters)
{
	for (auto &expression : expressions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);

		if (!referenced_tables.empty() && IsSubset(referenced_tables, left_tables))
		{
			left_filters.push_back(std::move(expression));
		}
		else if (!referenced_tables.empty() && IsSubset(referenced_tables, right_tables))
		{
			right_filters.push_back(std::move(expression));
		}
		else if (route_non_left_to_right && !referenced_tables.empty())
		{
			bool references_left = false;
			for (auto table_index : referenced_tables)
			{
				if (left_tables.find(table_index) != left_tables.end())
				{
					references_left = true;
					break;
				}
			}
			if (!references_left)
				right_filters.push_back(std::move(expression));
			else
				keep_filters.push_back(std::move(expression));
		}
		else
		{
			keep_filters.push_back(std::move(expression));
		}
	}
}

std::unique_ptr<LogicalOperator>
MakeCrossProductNode(std::unique_ptr<LogicalOperator> left,
					 std::unique_ptr<LogicalOperator> right)
{
	auto cross_product = std::make_unique<LogicalCrossProduct>();
	cross_product->children.push_back(std::move(left));
	cross_product->children.push_back(std::move(right));
	cross_product->estimated_cardinality = SaturatingCardinalityMul(
		cross_product->children[0]->estimated_cardinality,
		cross_product->children[1]->estimated_cardinality);
	return cross_product;
}

struct JoinConditionPushPolicy {
	bool push_left = false;
	bool push_right = false;
	bool convert_empty_inner_join = false;
};

JoinConditionPushPolicy
GetJoinConditionPushPolicy(const LogicalOperator &join_plan)
{
	if (join_plan.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		join_plan.type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		const auto &dep = static_cast<const LogicalComparisonJoin &>(join_plan);
		if (dep.join_type == JOIN_MARK && dep.null_aware_mark)
			return {false, false, false};
		return {false, true, false};
	}
	if (join_plan.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
		return {};

	const auto &join = static_cast<const LogicalComparisonJoin &>(join_plan);
	switch (join.join_type)
	{
		case JOIN_INNER:
			return {true, true, true};
		case JOIN_LEFT:
			return {false, true, false};
		case JOIN_RIGHT:
			return {true, false, false};
		case JOIN_SEMI:
			return {true, true, false};
		case JOIN_ANTI:
			return {false, true, false};
		case JOIN_MARK:
			return {false, !join.null_aware_mark, false};
		case JOIN_SINGLE:
			return {false, true, false};
		default:
			return {};
	}
}

std::unique_ptr<LogicalOperator>
PushJoinConditionFilters(FilterPushdown &rewriter, std::unique_ptr<LogicalOperator> join_plan)
{
	if (!join_plan ||
		(join_plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 join_plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		 join_plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN))
	{
		return join_plan;
	}

	auto *join = static_cast<LogicalComparisonJoin *>(join_plan.get());
	SplitConjunctionList(join->conditions);

	std::set<size_t> left_tables;
	std::set<size_t> right_tables;
	CollectOutputTables(join->children[0].get(), left_tables);
	CollectOutputTables(join->children[1].get(), right_tables);

	std::vector<std::unique_ptr<Expression>> keep_conditions;
	std::vector<std::unique_ptr<Expression>> left_filters;
	std::vector<std::unique_ptr<Expression>> right_filters;

	const auto push_policy = GetJoinConditionPushPolicy(*join_plan);
	const bool route_non_left_to_right =
		push_policy.push_right &&
		(join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI);
	SplitFiltersByChildTables(join->conditions, left_tables, right_tables, route_non_left_to_right,
							  keep_conditions, left_filters, right_filters);

	if (push_policy.push_left && !left_filters.empty())
	{
		join->children[0] =
			rewriter.Optimize(MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
	}
	else
	{
		for (auto &expression : left_filters)
			keep_conditions.push_back(std::move(expression));
	}

	if ((join->join_type == JOIN_INNER ||
		 join->join_type == JOIN_LEFT ||
		 join->join_type == JOIN_SEMI ||
		 join->join_type == JOIN_ANTI) &&
		join->children.size() == 2 && join->children[0] && join->children[1])
	{
		std::map<BindingKey, const BoundConstantExpression *> left_const_eqs;
		CollectKnownOutputConstants(join->children[0].get(), left_const_eqs);
		if (!left_const_eqs.empty())
		{
			std::map<BindingKey, const BoundConstantExpression *> right_const_eqs;
			CollectKnownOutputConstants(join->children[1].get(), right_const_eqs);
			for (const auto &cond : keep_conditions)
			{
				if (!cond || cond->type != ExpressionType::BOUND_FUNCTION)
					continue;
				const auto *fn = static_cast<const BoundFunctionExpression *>(cond.get());
				if (auto derived = TryDeriveRightFilterFromLeftConstant(
						fn, left_const_eqs, right_tables, &right_const_eqs))
				{
					right_filters.push_back(std::move(derived));
				}
			}
		}
	}

	if (push_policy.push_right && !right_filters.empty())
	{
		join->children[1] = rewriter.Optimize(
			MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
	}
	else
	{
		for (auto &expression : right_filters)
			keep_conditions.push_back(std::move(expression));
	}

	join->conditions = std::move(keep_conditions);
	if (push_policy.convert_empty_inner_join && join->conditions.empty())
		return MakeCrossProductNode(std::move(join->children[0]), std::move(join->children[1]));
	return join_plan;
}

}  // namespace

OptimizerPass
FilterPushdown::Pass() const
{
	return OptimizerPass::FILTER_PUSHDOWN;
}

void
FilterPushdown::SplitConjunctions(std::vector<std::unique_ptr<Expression>> &expressions)
{
	SplitConjunctionList(expressions);
}

void
FilterPushdown::CheckMarkToSemi(LogicalOperator *plan, std::set<size_t> table_bindings)
{
	DisableMarkJoinConversionForConsumedMarkers(plan, std::move(table_bindings));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoCrossProduct(std::unique_ptr<LogicalOperator> filter_plan)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto cross_product = std::move(filter_plan->children[0]);
	auto *cross = static_cast<LogicalCrossProduct *>(cross_product.get());

	std::set<size_t> left_tables;
	std::set<size_t> right_tables;
	CollectOutputTables(cross->children[0].get(), left_tables);
	CollectOutputTables(cross->children[1].get(), right_tables);

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> left_filters;
	std::vector<std::unique_ptr<Expression>> right_filters;
	SplitFiltersByChildTables(filter->expressions, left_tables, right_tables, false,
							  keep_filters, left_filters, right_filters);

	if (!left_filters.empty())
		cross->children[0] = Rewrite(MakeFilterNode(std::move(cross->children[0]), std::move(left_filters)));
	if (!right_filters.empty())
		cross->children[1] = Rewrite(MakeFilterNode(std::move(cross->children[1]), std::move(right_filters)));

	if (!keep_filters.empty() && cross->children.size() == 2 && cross->children[0] && cross->children[1])
	{
		std::map<BindingKey, const BoundConstantExpression *> left_const_eqs;
		std::map<BindingKey, const BoundConstantExpression *> right_const_eqs;
		CollectKnownOutputConstants(cross->children[0].get(), left_const_eqs);
		CollectKnownOutputConstants(cross->children[1].get(), right_const_eqs);

		std::vector<std::unique_ptr<Expression>> derived_right_filters;
		std::vector<std::unique_ptr<Expression>> derived_left_filters;
		for (const auto &cond : keep_filters)
		{
			if (!cond || cond->type != ExpressionType::BOUND_FUNCTION)
				continue;
			const auto *fn = static_cast<const BoundFunctionExpression *>(cond.get());
			if (!left_const_eqs.empty())
			{
				if (auto derived = TryDeriveRightFilterFromLeftConstant(
						fn, left_const_eqs, right_tables, &right_const_eqs))
				{
					derived_right_filters.push_back(std::move(derived));
				}
			}
			if (!right_const_eqs.empty())
			{
				if (auto derived = TryDeriveRightFilterFromLeftConstant(
						fn, right_const_eqs, left_tables, &left_const_eqs))
				{
					derived_left_filters.push_back(std::move(derived));
				}
			}
		}
		if (!derived_left_filters.empty())
		{
			cross->children[0] =
				Rewrite(MakeFilterNode(std::move(cross->children[0]), std::move(derived_left_filters)));
		}
		if (!derived_right_filters.empty())
		{
			cross->children[1] =
				Rewrite(MakeFilterNode(std::move(cross->children[1]), std::move(derived_right_filters)));
		}
	}

	if (keep_filters.empty())
	{
		cross_product->estimated_cardinality = SaturatingCardinalityMul(
			cross_product->children[0]->estimated_cardinality,
			cross_product->children[1]->estimated_cardinality);
		return cross_product;
	}
	return MakeFilterNode(std::move(cross_product), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoProjection(std::unique_ptr<LogicalOperator> filter_plan)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto projection_plan = std::move(filter_plan->children[0]);
	auto *projection = static_cast<LogicalProjection *>(projection_plan.get());
	if (projection->children.size() != 1 || !projection->children[0])
		return MakeFilterNode(std::move(projection_plan), std::move(filter->expressions));

	std::map<BindingKey, Expression *> replacements;
	for (size_t i = 0; i < projection->expressions.size(); ++i)
		replacements.emplace(BindingKey{projection->table_index.index, i}, projection->expressions[i].get());

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	for (auto &expression : filter->expressions)
	{
		if (CanRewriteProjectionFilter(expression.get(), replacements))
		{
			auto rewritten = CloneExpressionWithExpressionReplacements(expression.get(), replacements);
			if (!IsExpressionStaticallyTrue(rewritten.get()))
				push_filters.push_back(std::move(rewritten));
		}
		else
		{
			keep_filters.push_back(std::move(expression));
		}
	}

	if (!push_filters.empty())
	{
		projection->children[0] =
			Rewrite(MakeFilterNode(std::move(projection->children[0]), std::move(push_filters)));
		projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
	}

	if (keep_filters.empty())
		return projection_plan;
	return MakeFilterNode(std::move(projection_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoAggregate(std::unique_ptr<LogicalOperator> filter_plan)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto aggregate_plan = std::move(filter_plan->children[0]);
	auto *aggregate = static_cast<LogicalAggregate *>(aggregate_plan.get());
	if (aggregate->children.size() != 1 || !aggregate->children[0] || aggregate->groups.empty())
		return MakeFilterNode(std::move(aggregate_plan), std::move(filter->expressions));

	std::map<BindingKey, Expression *> replacements;
	for (size_t i = 0; i < aggregate->groups.size(); ++i)
		replacements.emplace(BindingKey{aggregate->group_index.index, i}, aggregate->groups[i].get());

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	for (auto &expression : filter->expressions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);
		if (referenced_tables.empty() ||
			referenced_tables.find(aggregate->aggregate_index.index) != referenced_tables.end() ||
			!IsSubset(referenced_tables, std::set<size_t>{aggregate->group_index.index}))
		{
			keep_filters.push_back(std::move(expression));
			continue;
		}
		push_filters.push_back(
			CloneExpressionWithExpressionReplacements(expression.get(), replacements));
	}

	if (!push_filters.empty())
	{
		aggregate->children[0] =
			Rewrite(MakeFilterNode(std::move(aggregate->children[0]), std::move(push_filters)));
	}

	if (keep_filters.empty())
		return aggregate_plan;
	return MakeFilterNode(std::move(aggregate_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoSetOperation(std::unique_ptr<LogicalOperator> filter_plan)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto setop_plan = std::move(filter_plan->children[0]);
	auto *setop = static_cast<LogicalSetOperation *>(setop_plan.get());
	if (setop->setop_type != SetOperationType::UNION || !setop->all ||
		setop->children.size() != 2 || !setop->children[0] || !setop->children[1] ||
		setop->output_names.empty())
	{
		return MakeFilterNode(std::move(setop_plan), std::move(filter->expressions));
	}

	const size_t ncols = setop->output_names.size();
	std::vector<ColumnBinding> branch_bindings[2];
	std::vector<std::string> branch_names[2];
	std::vector<core::LogicalType> branch_types[2];
	for (size_t b = 0; b < 2; ++b)
	{
		if (!TryExtractBranchOutputs(
				setop->children[b].get(), ncols, branch_bindings[b], branch_names[b], &branch_types[b]))
		{
			return MakeFilterNode(std::move(setop_plan), std::move(filter->expressions));
		}
	}

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	const std::set<size_t> setop_table{setop->table_index.index};
	for (auto &expression : filter->expressions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);
		if (!referenced_tables.empty() && IsSubset(referenced_tables, setop_table))
			push_filters.push_back(std::move(expression));
		else
			keep_filters.push_back(std::move(expression));
	}

	if (push_filters.empty())
		return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));

	std::vector<std::unique_ptr<Expression>> branch_filters[2];
	bool branch_false[2] = {false, false};
	for (size_t b = 0; b < 2; ++b)
	{
		std::vector<std::unique_ptr<BoundColumnRefExpression>> refs;
		std::map<BindingKey, Expression *> replacements;
		refs.reserve(ncols);
		for (size_t i = 0; i < ncols; ++i)
		{
			refs.push_back(std::make_unique<BoundColumnRefExpression>(
				branch_bindings[b][i],
				"setop_branch",
				branch_names[b][i],
				i < branch_types[b].size() ? branch_types[b][i] : core::LogicalType::Invalid()));
			replacements.emplace(BindingKey{setop->table_index.index, i}, refs.back().get());
		}
		branch_filters[b].reserve(push_filters.size());
		for (const auto &expression : push_filters)
		{
			branch_filters[b].push_back(
				CloneExpressionWithExpressionReplacements(expression.get(), replacements));
		}
		branch_false[b] = IsBranchStaticallyFalse(setop->children[b].get(), branch_filters[b]);
	}

	if (branch_false[0] != branch_false[1])
	{
		const size_t survivor = branch_false[0] ? 1 : 0;
		auto survivor_child = std::move(setop->children[survivor]);
		if (!branch_filters[survivor].empty())
		{
			survivor_child = Rewrite(
				MakeFilterNode(std::move(survivor_child), std::move(branch_filters[survivor])));
		}
		auto proj = std::make_unique<LogicalProjection>(setop->table_index);
		proj->output_names = setop->output_names;
		proj->output_semantic_keys = setop->output_semantic_keys;
		proj->expressions.reserve(ncols);
		for (size_t i = 0; i < ncols; ++i)
		{
			std::string col_name = i < setop->output_names.size()
				? setop->output_names[i]
				: "col" + std::to_string(i + 1);
			proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				branch_bindings[survivor][i],
				"setop",
				std::move(col_name),
				i < branch_types[survivor].size()
					? branch_types[survivor][i]
					: core::LogicalType::Invalid()));
		}
		proj->estimated_cardinality = survivor_child ? survivor_child->estimated_cardinality : 0;
		proj->children.push_back(std::move(survivor_child));
		if (keep_filters.empty())
			return proj;
		return MakeFilterNode(std::move(proj), std::move(keep_filters));
	}

	for (size_t b = 0; b < 2; ++b)
	{
		if (!branch_filters[b].empty())
		{
			setop->children[b] = Rewrite(
				MakeFilterNode(std::move(setop->children[b]), std::move(branch_filters[b])));
		}
	}
	setop->estimated_cardinality = SaturatingCardinalityAdd(
		setop->children[0] ? setop->children[0]->estimated_cardinality : 0,
		setop->children[1] ? setop->children[1]->estimated_cardinality : 0);

	if (keep_filters.empty())
		return setop_plan;
	return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::Rewrite(std::unique_ptr<LogicalOperator> plan)
{
	for (auto &child : plan->children)
		child = Rewrite(std::move(child));

	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		plan = PushJoinConditionFilters(*this, std::move(plan));
	}

	if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
		plan->children.size() != 1 ||
		!plan->children[0])
	{
		return plan;
	}

	auto *filter = static_cast<LogicalFilter *>(plan.get());
	SplitConjunctions(filter->expressions);
	if (HasContradictoryConjuncts(filter->expressions))
	{
		ForceSubtreeScansEmpty(plan->children[0].get());
		filter->expressions.clear();
		filter->expressions.push_back(
			std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
		plan->estimated_cardinality = 0;
		return plan;
	}

	auto &child = plan->children[0];
	if (child->type == LogicalOperatorType::LOGICAL_FILTER &&
		child->children.size() == 1 &&
		child->children[0])
	{
		auto *child_filter = static_cast<LogicalFilter *>(child.get());
		for (auto &expression : filter->expressions)
			child_filter->expressions.push_back(std::move(expression));
		return Rewrite(std::move(child));
	}
	if (child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
		return PushIntoCrossProduct(std::move(plan));

	if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		child->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		child->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		auto join_plan = std::move(child);
		auto *join = static_cast<LogicalComparisonJoin *>(join_plan.get());
		const auto push_policy = GetJoinConditionPushPolicy(*join_plan);

		std::set<size_t> left_tables;
		std::set<size_t> right_tables;
		CollectOutputTables(join->children[0].get(), left_tables);
		CollectOutputTables(join->children[1].get(), right_tables);

		std::vector<std::unique_ptr<Expression>> keep_filters;
		std::vector<std::unique_ptr<Expression>> left_filters;
		std::vector<std::unique_ptr<Expression>> right_filters;
		const bool route_non_left_to_right =
			push_policy.push_right &&
			(join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI);
		SplitFiltersByChildTables(filter->expressions, left_tables, right_tables,
								  route_non_left_to_right,
								  keep_filters, left_filters, right_filters);

		const bool is_setop_join =
			join->null_keys_match &&
			(join->join_type == JOIN_ANTI || join->join_type == JOIN_SEMI);
		auto reject_throwing_setop_filters =
			[&](std::vector<std::unique_ptr<Expression>> &side_filters) {
				if (!is_setop_join)
					return;
				std::vector<std::unique_ptr<Expression>> safe;
				safe.reserve(side_filters.size());
				for (auto &expr : side_filters)
				{
					if (!IsSafeSetopPushFilter(expr.get()))
						keep_filters.push_back(std::move(expr));
					else
						safe.push_back(std::move(expr));
				}
				side_filters = std::move(safe);
			};
		reject_throwing_setop_filters(left_filters);
		reject_throwing_setop_filters(right_filters);

		const bool can_push_where_left =
			join->join_type != JOIN_RIGHT && join->join_type != JOIN_FULL;
		const bool can_push_where_right =
			join->join_type == JOIN_INNER ||
			join->join_type == JOIN_RIGHT ||
			join->join_type == JOIN_SEMI ||
			join->join_type == JOIN_ANTI;

		if (!left_filters.empty())
		{
			if (can_push_where_left)
			{
				if (join->join_type == JOIN_LEFT ||
					join->join_type == JOIN_ANTI ||
					join->join_type == JOIN_SEMI)
				{
					std::map<BindingKey, const BoundConstantExpression *> left_const_eqs;
					for (const auto &lf : left_filters)
					{
						if (!lf || lf->type != ExpressionType::BOUND_FUNCTION)
							continue;
						const auto *fn = static_cast<const BoundFunctionExpression *>(lf.get());
						if (fn->function_name != "=" || fn->children.size() != 2)
							continue;
						const BoundColumnRefExpression *col = nullptr;
						const BoundConstantExpression *con = nullptr;
						if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF)
						{
							col = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
							con = UnwrapConstantExpr(fn->children[1].get());
						}
						else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF)
						{
							col = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
							con = UnwrapConstantExpr(fn->children[0].get());
						}
						if (col && con && !con->IsNull() && !IsParamConstant(con))
							left_const_eqs[ToBindingKey(col->binding)] = con;
					}
					if (!left_const_eqs.empty())
					{
						SplitConjunctions(join->conditions);
						std::vector<std::unique_ptr<Expression>> derived_right_filters;
						for (const auto &cond : join->conditions)
						{
							if (!cond || cond->type != ExpressionType::BOUND_FUNCTION)
								continue;
							const auto *fn =
								static_cast<const BoundFunctionExpression *>(cond.get());
							if (auto derived = TryDeriveRightFilterFromLeftConstant(
									fn, left_const_eqs, right_tables))
							{
								derived_right_filters.push_back(std::move(derived));
							}
						}
						if (!derived_right_filters.empty())
						{
							join->children[1] = Rewrite(MakeFilterNode(
								std::move(join->children[1]), std::move(derived_right_filters)));
						}
					}
				}
				join->children[0] =
					Rewrite(MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
			}
			else
			{
				for (auto &expression : left_filters)
					keep_filters.push_back(std::move(expression));
			}
		}
		if (!right_filters.empty())
		{
			if (can_push_where_right && push_policy.push_right)
			{
				join->children[1] =
					Rewrite(MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
			}
			else
			{
				for (auto &expression : right_filters)
					keep_filters.push_back(std::move(expression));
			}
		}

		if (keep_filters.empty())
			return join_plan;
		SimplifyExistsStyleMarkJoinFilter(join_plan, keep_filters);
		if (keep_filters.empty())
			return join_plan;

		if (join_plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			join->join_type == JOIN_SINGLE &&
			!join->dependent &&
			!join->has_mark_index &&
			join->conditions.empty() &&
			join->children.size() == 2 && join->children[0] && join->children[1])
		{
			auto is_uncorr_single_link = [](const LogicalOperator *op) -> bool {
				if (!op || op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
					op->children.size() != 2 || !op->children[0] || !op->children[1])
				{
					return false;
				}
				const auto *sj = static_cast<const LogicalComparisonJoin *>(op);
				return sj->join_type == JOIN_SINGLE &&
					   !sj->dependent &&
					   !sj->has_mark_index &&
					   sj->conditions.empty() &&
					   !SubtreeContainsDelimGet(sj->children[1].get());
			};
			std::vector<LogicalOperator *> single_chain;
			std::set<size_t> chain_single_tables;
			bool chain_all_safe = true;
			LogicalOperator *cursor = join_plan.get();
			while (is_uncorr_single_link(cursor))
			{
				single_chain.push_back(cursor);
				CollectOutputTables(cursor->children[1].get(), chain_single_tables);
				if (!IsSubplanProvablyAtMostOneRow(cursor->children[1].get()) ||
					!IsSubplanGuaranteedNonThrowing(cursor->children[1].get()))
				{
					chain_all_safe = false;
				}
				cursor = cursor->children[0].get();
			}
			LogicalOperator *bottom_single =
				single_chain.empty() ? nullptr : single_chain.back();
			LogicalOperator *inner_op =
				bottom_single ? bottom_single->children[0].get() : nullptr;
			const bool inner_is_cross =
				inner_op && (inner_op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
			const bool inner_is_join =
				inner_op &&
				(inner_op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
				 inner_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
			const bool inner_is_delim_join =
				inner_op && (inner_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
			const bool inner_is_unguarded_delim_join =
				inner_is_delim_join &&
				!static_cast<const LogicalDependentJoin *>(inner_op)->has_branch_guard;
			bool can_push_inner_left = false;
			bool can_push_inner_right = false;
			bool other_side_can_filter_rows = false;
			if (inner_op && inner_op->children.size() == 2 &&
				inner_op->children[0] && inner_op->children[1])
			{
				if (inner_is_cross)
				{
					can_push_inner_left = true;
					can_push_inner_right = true;
					other_side_can_filter_rows = true;
				}
				else if (inner_is_join)
				{
					const auto *ij = static_cast<const LogicalComparisonJoin *>(inner_op);
					if (!ij->dependent)
					{
						if (ij->join_type == JOIN_INNER)
						{
							can_push_inner_left = true;
							can_push_inner_right = true;
							other_side_can_filter_rows = true;
						}
						else if (ij->join_type == JOIN_LEFT)
						{
							can_push_inner_left = true;
						}
						else if ((ij->join_type == JOIN_SEMI || ij->join_type == JOIN_ANTI) &&
								 (!ij->null_keys_match || inner_is_delim_join))
						{
							can_push_inner_left = true;
							other_side_can_filter_rows = true;
						}
					}
				}
			}
			if (other_side_can_filter_rows && !chain_all_safe)
			{
				can_push_inner_left = false;
				can_push_inner_right = false;
			}
			if (can_push_inner_left || can_push_inner_right)
			{
				std::set<size_t> inner_left_tables;
				std::set<size_t> inner_right_tables;
				CollectOutputTables(inner_op->children[0].get(), inner_left_tables);
				CollectOutputTables(inner_op->children[1].get(), inner_right_tables);
				const bool allow_throwing_on_left =
					!other_side_can_filter_rows ||
					(inner_is_unguarded_delim_join && chain_all_safe);
				const bool allow_throwing_on_right = !other_side_can_filter_rows;
				size_t left_matches = 0;
				size_t right_matches = 0;
				for (const auto &f : keep_filters)
				{
					const bool f_safe = IsGuaranteedNonThrowingOptimizerExpr(f.get());
					std::set<size_t> refs;
					CollectReferencedTables(f.get(), refs);
					bool touches_single = false;
					std::set<size_t> non_single;
					for (size_t t : refs)
					{
						if (chain_single_tables.count(t))
							touches_single = true;
						else
							non_single.insert(t);
					}
					if (!touches_single || non_single.empty())
						continue;
					if (can_push_inner_left && (allow_throwing_on_left || f_safe) &&
						IsSubset(non_single, inner_left_tables))
					{
						++left_matches;
					}
					else if (can_push_inner_right && (allow_throwing_on_right || f_safe) &&
							 IsSubset(non_single, inner_right_tables))
					{
						++right_matches;
					}
				}
				if (left_matches > 0 || right_matches > 0)
				{
					const size_t target_side =
						(left_matches >= right_matches && left_matches > 0) ? 0 : 1;
					const bool allow_throwing =
						(target_side == 0) ? allow_throwing_on_left : allow_throwing_on_right;
					std::set<size_t> target_tables =
						(target_side == 0) ? inner_left_tables : inner_right_tables;
					target_tables.insert(chain_single_tables.begin(), chain_single_tables.end());
					std::vector<std::unique_ptr<Expression>> pushed_filters;
					std::vector<std::unique_ptr<Expression>> remaining_filters;
					for (auto &f : keep_filters)
					{
						std::set<size_t> refs;
						CollectReferencedTables(f.get(), refs);
						if (!refs.empty() && IsSubset(refs, target_tables) &&
							(allow_throwing || IsGuaranteedNonThrowingOptimizerExpr(f.get())))
						{
							pushed_filters.push_back(std::move(f));
						}
						else
						{
							remaining_filters.push_back(std::move(f));
						}
					}
					auto inner_plan = std::move(bottom_single->children[0]);
					bottom_single->children[0] = std::move(inner_plan->children[target_side]);
					const size_t base_card = bottom_single->children[0]->estimated_cardinality;
					for (LogicalOperator *s_op : single_chain)
						s_op->estimated_cardinality = base_card;
					inner_plan->children[target_side] =
						Rewrite(MakeFilterNode(std::move(join_plan), std::move(pushed_filters)));
					if (remaining_filters.empty())
						return inner_plan;
					return Rewrite(
						MakeFilterNode(std::move(inner_plan), std::move(remaining_filters)));
				}
			}
		}
		if (join->join_type == JOIN_INNER && !join->null_keys_match)
		{
			for (auto &expression : keep_filters)
				join->conditions.push_back(std::move(expression));
			return join_plan;
		}
		return MakeFilterNode(std::move(join_plan), std::move(keep_filters));
	}

	if (child->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		child->children.size() == 1 && child->children[0])
	{
		return PushIntoProjection(std::move(plan));
	}

	if (child->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
		child->children.size() == 1 && child->children[0])
	{
		return PushIntoAggregate(std::move(plan));
	}

	if (child->type == LogicalOperatorType::LOGICAL_SET_OPERATION &&
		child->children.size() == 2 && child->children[0] && child->children[1])
	{
		return PushIntoSetOperation(std::move(plan));
	}

	if ((child->type == LogicalOperatorType::LOGICAL_ORDER ||
		 child->type == LogicalOperatorType::LOGICAL_DISTINCT ||
		 child->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS) &&
		child->children.size() == 1 && child->children[0])
	{
		auto wrapper_plan = std::move(child);
		std::set<size_t> child_tables;
		CollectOutputTables(wrapper_plan->children[0].get(), child_tables);

		std::set<BindingKey> distinct_bindings;
		bool check_distinct_keys = false;
		if (wrapper_plan->type == LogicalOperatorType::LOGICAL_DISTINCT)
		{
			const auto &distinct = static_cast<const LogicalDistinct &>(*wrapper_plan);
			if (!distinct.expressions.empty())
			{
				check_distinct_keys = true;
				for (const auto &de : distinct.expressions)
				{
					if (de && de->type == ExpressionType::BOUND_COLUMN_REF)
					{
						distinct_bindings.insert(ToBindingKey(
							static_cast<const BoundColumnRefExpression *>(de.get())->binding));
					}
				}
			}
		}

		auto cols_in_distinct = [&](const Expression *e) -> bool {
			std::set<BindingKey> expr_bindings;
			CollectExpressionBindings(e, expr_bindings);
			for (const auto &bk : expr_bindings)
			{
				if (distinct_bindings.count(bk) == 0)
					return false;
			}
			return true;
		};

		std::vector<std::unique_ptr<Expression>> keep_filters;
		std::vector<std::unique_ptr<Expression>> push_filters;
		for (auto &expression : filter->expressions)
		{
			std::set<size_t> referenced_tables;
			CollectReferencedTables(expression.get(), referenced_tables);
			const bool distinct_ok = !check_distinct_keys || cols_in_distinct(expression.get());
			if (distinct_ok && !referenced_tables.empty() &&
				IsSubset(referenced_tables, child_tables))
			{
				push_filters.push_back(std::move(expression));
			}
			else
			{
				keep_filters.push_back(std::move(expression));
			}
		}

		if (!push_filters.empty())
		{
			wrapper_plan->children[0] =
				Rewrite(MakeFilterNode(std::move(wrapper_plan->children[0]), std::move(push_filters)));
			wrapper_plan->estimated_cardinality =
				wrapper_plan->children[0]->estimated_cardinality;
		}
		if (keep_filters.empty())
			return wrapper_plan;
		return MakeFilterNode(std::move(wrapper_plan), std::move(keep_filters));
	}

	if (child->type == LogicalOperatorType::LOGICAL_WINDOW &&
		child->children.size() == 1 && child->children[0])
	{
		auto *win = static_cast<LogicalWindow *>(child.get());
		if (win->window_exprs.size() == 1)
		{
			std::string wfn = win->window_exprs[0].function_name;
			std::transform(wfn.begin(), wfn.end(), wfn.begin(),
						   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
			if (wfn == "row_number" ||
				(!win->orders.empty() && (wfn == "rank" || wfn == "dense_rank")))
			{
				auto unwrap_cast = [](const Expression *e) -> const Expression * {
					while (e)
					{
						if (e->type == ExpressionType::BOUND_CAST)
						{
							const auto *cast = static_cast<const BoundCastExpression *>(e);
							const auto kid = cast->bound_fn.native_kernel_id;
							if (kid == core::NativeKernelId::kCastIntToInt ||
								kid == core::NativeKernelId::kCastIntToDec ||
								kid == core::NativeKernelId::kCastIntToFloat)
							{
								e = cast->child.get();
								continue;
							}
							break;
						}
						if (e->type == ExpressionType::BOUND_FUNCTION)
						{
							const auto *fn = static_cast<const BoundFunctionExpression *>(e);
							if (fn->children.size() == 1 &&
								core::IsNumericCoercionCastName(fn->function_name))
							{
								e = fn->children[0].get();
								continue;
							}
						}
						break;
					}
					return e;
				};
				auto parse_pos_int = [](const BoundConstantExpression *c, int64_t &out) -> bool {
					if (!c || c->IsNull() || IsParamConstant(c))
						return false;
					if (c->val.HasInt64())
					{
						out = c->val.GetInt64();
						return true;
					}
					const std::string &txt = c->Text();
					if (txt.empty())
						return false;
					char *end = nullptr;
					errno = 0;
					const long long val = std::strtoll(txt.c_str(), &end, 10);
					if (errno != 0 || end == txt.c_str() || *end != '\0')
						return false;
					out = static_cast<int64_t>(val);
					return true;
				};
				for (const auto &expr : filter->expressions)
				{
					if (!expr || expr->type != ExpressionType::BOUND_FUNCTION)
						continue;
					const auto *fn = static_cast<const BoundFunctionExpression *>(expr.get());
					if (fn->children.size() != 2)
						continue;
					const Expression *lhs = unwrap_cast(fn->children[0].get());
					const Expression *rhs = unwrap_cast(fn->children[1].get());
					const BoundColumnRefExpression *col = nullptr;
					const BoundConstantExpression *con = nullptr;
					bool col_on_left = true;
					if (lhs && rhs &&
						lhs->type == ExpressionType::BOUND_COLUMN_REF &&
						rhs->type == ExpressionType::BOUND_CONSTANT)
					{
						col = static_cast<const BoundColumnRefExpression *>(lhs);
						con = static_cast<const BoundConstantExpression *>(rhs);
						col_on_left = true;
					}
					else if (lhs && rhs &&
							 rhs->type == ExpressionType::BOUND_COLUMN_REF &&
							 lhs->type == ExpressionType::BOUND_CONSTANT)
					{
						col = static_cast<const BoundColumnRefExpression *>(rhs);
						con = static_cast<const BoundConstantExpression *>(lhs);
						col_on_left = false;
					}
					else
					{
						continue;
					}
					if (col->binding.table_index.index != win->table_index.index ||
						col->binding.column_index.index != 0)
					{
						continue;
					}
					int64_t k = 0;
					if (!parse_pos_int(con, k))
						continue;
					int64_t eff_k = 0;
					const std::string &op = fn->function_name;
					if ((col_on_left && (op == "<=" || op == "=")) ||
						(!col_on_left && (op == ">=" || op == "=")))
					{
						eff_k = k;
					}
					else if ((col_on_left && op == "<") || (!col_on_left && op == ">"))
					{
						eff_k = k - 1;
					}
					else
					{
						continue;
					}
					if (eff_k > 0)
					{
						const uint64_t lim = static_cast<uint64_t>(eff_k);
						win->rank_limit =
							(win->rank_limit == 0) ? lim : std::min(win->rank_limit, lim);
					}
				}
			}
		}

		if (!win->partitions.empty())
		{
			std::vector<std::unique_ptr<Expression>> keep_filters;
			std::vector<std::unique_ptr<Expression>> push_filters;
			for (auto &expression : filter->expressions)
			{
				if (CanPushFilterThroughWindow(expression.get(), *win))
					push_filters.push_back(std::move(expression));
				else
					keep_filters.push_back(std::move(expression));
			}
			if (!push_filters.empty())
			{
				auto window_plan = std::move(child);
				window_plan->children[0] = Rewrite(
					MakeFilterNode(std::move(window_plan->children[0]), std::move(push_filters)));
				window_plan->estimated_cardinality =
					window_plan->children[0]->estimated_cardinality;
				if (keep_filters.empty())
					return window_plan;
				return MakeFilterNode(std::move(window_plan), std::move(keep_filters));
			}
			filter->expressions = std::move(keep_filters);
		}
		return plan;
	}

	return plan;
}

std::unique_ptr<LogicalOperator>
FilterPushdown::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	FoldConstantNullExpressionsInPlan(plan.get());
	PruneConstantOrderKeysInPlan(plan);
	CheckMarkToSemi(plan.get(), {});
	plan = Rewrite(std::move(plan));
	PropagateEmptySubtreesIfSafe(plan.get());
	OrderFilterConjunctsInPlan(plan.get());
	return plan;
}

}  // namespace yaap
