#include "optimizer/rules/aggregation/self_join_aggregate_rewrite.hpp"

#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/subtree_rewrite.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
ExtractSimpleEquality(const Expression *expr,
					  const BoundColumnRefExpression *&lhs,
					  const BoundColumnRefExpression *&rhs)
{
	if (!expr || expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->function_name != "=" || fn->children.size() != 2)
		return false;
	const Expression *left_u = core::UnwrapTransparentCastExpr(fn->children[0].get());
	const Expression *right_u = core::UnwrapTransparentCastExpr(fn->children[1].get());
	if (!left_u || !right_u ||
		left_u->type != ExpressionType::BOUND_COLUMN_REF ||
		right_u->type != ExpressionType::BOUND_COLUMN_REF)
	{
		return false;
	}
	lhs = static_cast<const BoundColumnRefExpression *>(left_u);
	rhs = static_cast<const BoundColumnRefExpression *>(right_u);
	return true;
}

void
CollectTransitiveEqualities(const LogicalOperator *op,
							std::vector<std::pair<BindingKey, BindingKey>> &eqs)
{
	if (!op)
		return;
	if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		const auto *join = static_cast<const LogicalComparisonJoin *>(op);
		if (join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI)
		{
			for (const auto &cond : join->conditions)
			{
				const BoundColumnRefExpression *l = nullptr;
				const BoundColumnRefExpression *r = nullptr;
				if (ExtractSimpleEquality(cond.get(), l, r))
					eqs.push_back({ToBindingKey(l->binding), ToBindingKey(r->binding)});
			}
		}
	}
	else if (op->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		const auto *proj = static_cast<const LogicalProjection *>(op);
		for (size_t i = 0; i < proj->expressions.size(); ++i)
		{
			const Expression *u = core::UnwrapTransparentCastExpr(proj->expressions[i].get());
			if (u && u->type == ExpressionType::BOUND_COLUMN_REF)
			{
				const auto *cr = static_cast<const BoundColumnRefExpression *>(u);
				eqs.push_back({{proj->table_index.index, i}, ToBindingKey(cr->binding)});
			}
		}
	}
	for (const auto &child : op->children)
		CollectTransitiveEqualities(child.get(), eqs);
}

std::set<BindingKey>
ComputeEqualityClass(const BindingKey &seed,
					 const std::vector<std::pair<BindingKey, BindingKey>> &eqs)
{
	std::set<BindingKey> cls{seed};
	bool changed = true;
	while (changed)
	{
		changed = false;
		for (const auto &e : eqs)
		{
			if (cls.count(e.first) > 0 && cls.count(e.second) == 0)
			{
				cls.insert(e.second);
				changed = true;
			}
			else if (cls.count(e.second) > 0 && cls.count(e.first) == 0)
			{
				cls.insert(e.first);
				changed = true;
			}
		}
	}
	return cls;
}

struct SemiAggMatch {
	std::unique_ptr<LogicalOperator> *producer_slot = nullptr;
	LogicalAggregate *inner_agg = nullptr;
	LogicalGet *inner_get = nullptr;
	std::vector<size_t> matched_inner_agg_indices;
};

bool
FindMatchingSemiFilteredAgg(std::unique_ptr<LogicalOperator> &node,
							const std::set<BindingKey> &a_key_class,
							const LogicalGet &outer_get,
							size_t outer_key_col,
							const std::vector<std::pair<std::string, size_t>> &needed_aggs,
							SemiAggMatch &out)
{
	if (!node)
		return false;
	if (node->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN && node->children.size() == 2)
	{
		auto *join = static_cast<LogicalComparisonJoin *>(node.get());
		if (join->join_type == JOIN_SEMI && join->conditions.size() == 1)
		{
			const BoundColumnRefExpression *lhs = nullptr;
			const BoundColumnRefExpression *rhs = nullptr;
			if (ExtractSimpleEquality(join->conditions[0].get(), lhs, rhs))
			{
				std::set<size_t> left_tables;
				std::set<size_t> right_tables;
				CollectOutputTables(join->children[0].get(), left_tables);
				CollectOutputTables(join->children[1].get(), right_tables);

				const BoundColumnRefExpression *x_ref = nullptr;
				const BoundColumnRefExpression *y_ref = nullptr;
				if (left_tables.count(lhs->binding.table_index.index) > 0 &&
					right_tables.count(rhs->binding.table_index.index) > 0)
				{
					x_ref = lhs;
					y_ref = rhs;
				}
				else if (left_tables.count(rhs->binding.table_index.index) > 0 &&
						 right_tables.count(lhs->binding.table_index.index) > 0)
				{
					x_ref = rhs;
					y_ref = lhs;
				}

				if (x_ref != nullptr && y_ref != nullptr &&
					a_key_class.count(ToBindingKey(x_ref->binding)) > 0 &&
					!SubtreeContainsDelimGet(join->children[1].get()))
				{
					std::unique_ptr<LogicalOperator> *cursor = &join->children[1];
					ColumnBinding y_binding = y_ref->binding;
					bool unwrap_ok = true;
					while (*cursor &&
						   ((*cursor)->type == LogicalOperatorType::LOGICAL_PROJECTION ||
							(*cursor)->type == LogicalOperatorType::LOGICAL_DISTINCT) &&
						   (*cursor)->children.size() == 1)
					{
						if ((*cursor)->type == LogicalOperatorType::LOGICAL_PROJECTION)
						{
							auto *proj = static_cast<LogicalProjection *>(cursor->get());
							if (!ResolveThroughProjection(proj, y_binding, y_binding))
							{
								unwrap_ok = false;
								break;
							}
						}
						cursor = &(*cursor)->children[0];
					}

					if (unwrap_ok && *cursor)
					{
						std::unique_ptr<LogicalOperator> *producer_slot = cursor;
						LogicalOperator *agg_cand = cursor->get();
						if (agg_cand->type == LogicalOperatorType::LOGICAL_FILTER &&
							agg_cand->children.size() == 1)
						{
							agg_cand = agg_cand->children[0].get();
						}
						if (agg_cand &&
							agg_cand->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
							agg_cand->children.size() == 1)
						{
							auto *inner_agg = static_cast<LogicalAggregate *>(agg_cand);
							if (inner_agg->groups.size() == 1 &&
								y_binding.table_index.index == inner_agg->group_index.index &&
								y_binding.column_index.index == 0)
							{
								LogicalProjection *inner_proj = nullptr;
								LogicalOperator *get_cand = inner_agg->children[0].get();
								if (get_cand &&
									get_cand->type == LogicalOperatorType::LOGICAL_PROJECTION &&
									get_cand->children.size() == 1)
								{
									inner_proj = static_cast<LogicalProjection *>(get_cand);
									get_cand = inner_proj->children[0].get();
								}
								if (get_cand && get_cand->type == LogicalOperatorType::LOGICAL_GET)
								{
									auto *inner_get = static_cast<LogicalGet *>(get_cand);
									if (SameLogicalGetFilters(outer_get, *inner_get))
									{
										const Expression *grp_u =
											core::UnwrapTransparentCastExpr(inner_agg->groups[0].get());
										ColumnBinding grp_b{};
										if (grp_u &&
											grp_u->type == ExpressionType::BOUND_COLUMN_REF &&
											ResolveThroughProjection(
												inner_proj,
												static_cast<const BoundColumnRefExpression *>(grp_u)->binding,
												grp_b) &&
											grp_b.table_index.index == inner_get->table_index.index &&
											grp_b.column_index.index == outer_key_col)
										{
											std::vector<size_t> matched_indices;
											bool all_aggs_found = true;
											for (const auto &need : needed_aggs)
											{
												bool found = false;
												for (size_t j = 0; j < inner_agg->expressions.size(); ++j)
												{
													const auto *ae =
														dynamic_cast<const BoundAggregateExpression *>(
															inner_agg->expressions[j].get());
													if (!ae || ae->is_distinct ||
														ae->filter_expr != nullptr ||
														!ae->order_by.empty() ||
														ae->is_ordered_set ||
														!ae->direct_args.empty() ||
														ae->function_name != need.first ||
														ae->children.size() != 1)
													{
														continue;
													}
													const Expression *arg_u =
														core::UnwrapTransparentCastExpr(
															ae->children[0].get());
													if (!arg_u ||
														arg_u->type != ExpressionType::BOUND_COLUMN_REF)
													{
														continue;
													}
													ColumnBinding arg_b{};
													if (!ResolveThroughProjection(
															inner_proj,
															static_cast<const BoundColumnRefExpression *>(
																arg_u)->binding,
															arg_b))
													{
														continue;
													}
													if (arg_b.table_index.index ==
															inner_get->table_index.index &&
														arg_b.column_index.index == need.second)
													{
														matched_indices.push_back(j);
														found = true;
														break;
													}
												}
												if (!found)
												{
													all_aggs_found = false;
													break;
												}
											}
											if (all_aggs_found)
											{
												out.producer_slot = producer_slot;
												out.inner_agg = inner_agg;
												out.inner_get = inner_get;
												out.matched_inner_agg_indices =
													std::move(matched_indices);
												return true;
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
	for (auto &child : node->children)
	{
		if (FindMatchingSemiFilteredAgg(
				child, a_key_class, outer_get, outer_key_col, needed_aggs, out))
		{
			return true;
		}
	}
	return false;
}

}  // namespace

bool
TryRewriteSelfJoinFilteredAgg(std::unique_ptr<LogicalOperator> &node, size_t &next_table_index)
{
	if (!node)
		return false;
	for (auto &child : node->children)
	{
		if (TryRewriteSelfJoinFilteredAgg(child, next_table_index))
			return true;
	}

	if (node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
		node->children.size() != 1 || !node->children[0])
	{
		return false;
	}
	auto *outer_agg = static_cast<LogicalAggregate *>(node.get());
	if (outer_agg->expressions.empty())
		return false;

	LogicalProjection *mid_proj = nullptr;
	LogicalOperator *join_cand = outer_agg->children[0].get();
	if (join_cand->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		join_cand->children.size() == 1)
	{
		mid_proj = static_cast<LogicalProjection *>(join_cand);
		join_cand = mid_proj->children[0].get();
	}
	if (!join_cand || join_cand->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		join_cand->children.size() != 2)
	{
		return false;
	}
	auto *outer_join = static_cast<LogicalComparisonJoin *>(join_cand);
	if (outer_join->join_type != JOIN_INNER || outer_join->conditions.size() != 1)
		return false;
	const BoundColumnRefExpression *jlhs = nullptr;
	const BoundColumnRefExpression *jrhs = nullptr;
	if (!ExtractSimpleEquality(outer_join->conditions[0].get(), jlhs, jrhs))
		return false;

	for (size_t b_side = 0; b_side < 2; ++b_side)
	{
		const size_t a_side = 1 - b_side;
		if (!outer_join->children[b_side] ||
			outer_join->children[b_side]->type != LogicalOperatorType::LOGICAL_GET)
		{
			continue;
		}
		auto *outer_get = static_cast<LogicalGet *>(outer_join->children[b_side].get());
		std::set<size_t> a_tables;
		CollectOutputTables(outer_join->children[a_side].get(), a_tables);

		ColumnBinding a_key{};
		ColumnBinding b_key{};
		if (a_tables.count(jlhs->binding.table_index.index) > 0 &&
			jrhs->binding.table_index.index == outer_get->table_index.index)
		{
			a_key = jlhs->binding;
			b_key = jrhs->binding;
		}
		else if (a_tables.count(jrhs->binding.table_index.index) > 0 &&
				 jlhs->binding.table_index.index == outer_get->table_index.index)
		{
			a_key = jrhs->binding;
			b_key = jlhs->binding;
		}
		else
		{
			continue;
		}

		bool groups_ok = true;
		for (const auto &g : outer_agg->groups)
		{
			std::set<BindingKey> grefs;
			CollectExpressionBindings(g.get(), grefs);
			for (const auto &r : grefs)
			{
				ColumnBinding b{TableIndex{r.first}, ProjectionIndex{r.second}};
				if (!ResolveThroughProjection(mid_proj, b, b))
				{
					groups_ok = false;
					break;
				}
				if (b.table_index.index == outer_get->table_index.index &&
					b.column_index.index != b_key.column_index.index)
				{
					groups_ok = false;
					break;
				}
			}
			if (!groups_ok)
				break;
		}
		if (!groups_ok)
			continue;

		std::vector<std::pair<std::string, size_t>> needed_aggs;
		bool aggs_ok = true;
		for (size_t i = 0; i < outer_agg->expressions.size(); ++i)
		{
			const auto *ae =
				dynamic_cast<const BoundAggregateExpression *>(outer_agg->expressions[i].get());
			if (!ae)
			{
				aggs_ok = false;
				break;
			}
			std::set<BindingKey> arefs;
			CollectExpressionBindings(ae, arefs);
			bool touches_b = false;
			for (const auto &r : arefs)
			{
				ColumnBinding b{TableIndex{r.first}, ProjectionIndex{r.second}};
				if (ResolveThroughProjection(mid_proj, b, b) &&
					b.table_index.index == outer_get->table_index.index)
				{
					touches_b = true;
					break;
				}
			}
			if (!touches_b)
			{
				aggs_ok = false;
				break;
			}
			if (ae->is_distinct ||
				ae->filter_expr != nullptr ||
				!ae->order_by.empty() ||
				ae->is_ordered_set ||
				!ae->direct_args.empty() ||
				ae->children.size() != 1 ||
				(ae->function_name != "sum" &&
				 ae->function_name != "min" &&
				 ae->function_name != "max"))
			{
				aggs_ok = false;
				break;
			}
			const Expression *arg_u = core::UnwrapTransparentCastExpr(ae->children[0].get());
			if (!arg_u || arg_u->type != ExpressionType::BOUND_COLUMN_REF)
			{
				aggs_ok = false;
				break;
			}
			ColumnBinding arg_b{};
			if (!ResolveThroughProjection(
					mid_proj,
					static_cast<const BoundColumnRefExpression *>(arg_u)->binding,
					arg_b) ||
				arg_b.table_index.index != outer_get->table_index.index)
			{
				aggs_ok = false;
				break;
			}
			needed_aggs.push_back({ae->function_name, arg_b.column_index.index});
		}
		if (!aggs_ok || needed_aggs.empty())
			continue;

		std::vector<std::pair<BindingKey, BindingKey>> a_eqs;
		CollectTransitiveEqualities(outer_join->children[a_side].get(), a_eqs);
		std::set<BindingKey> a_key_class = ComputeEqualityClass(ToBindingKey(a_key), a_eqs);

		SemiAggMatch match;
		if (!FindMatchingSemiFilteredAgg(outer_join->children[a_side],
										 a_key_class,
										 *outer_get,
										 b_key.column_index.index,
										 needed_aggs,
										 match))
		{
			continue;
		}

		const TableIndex cte_idx{++next_table_index};
		const TableIndex scan1_idx{++next_table_index};
		const TableIndex scan2_idx{++next_table_index};
		const std::string cte_name = "cte_agg_reuse_" + std::to_string(cte_idx.index);

		std::vector<ColumnBinding> cte_output_bindings;
		std::vector<std::string> cte_output_names;
		cte_output_bindings.push_back(
			ColumnBinding{match.inner_agg->group_index, ProjectionIndex{0}});
		cte_output_names.push_back(
			!match.inner_agg->group_names.empty() ? match.inner_agg->group_names[0] : "grp0");

		std::map<size_t, size_t> inner_agg_to_cte_pos;
		for (size_t idx : match.matched_inner_agg_indices)
		{
			if (inner_agg_to_cte_pos.count(idx) == 0)
			{
				const size_t pos = cte_output_bindings.size();
				inner_agg_to_cte_pos[idx] = pos;
				cte_output_bindings.push_back(
					ColumnBinding{match.inner_agg->aggregate_index, ProjectionIndex{idx}});
				cte_output_names.push_back(
					idx < match.inner_agg->aggregate_names.size()
						? match.inner_agg->aggregate_names[idx]
						: "agg" + std::to_string(idx));
			}
		}

		const size_t producer_card = (*match.producer_slot)->estimated_cardinality;

		auto scan1 = std::make_unique<LogicalCTERef>(scan1_idx, cte_idx, cte_name);
		scan1->output_names = cte_output_names;
		scan1->estimated_cardinality = producer_card;

		auto scan2 = std::make_unique<LogicalCTERef>(scan2_idx, cte_idx, cte_name);
		scan2->output_names = cte_output_names;
		scan2->estimated_cardinality = producer_card;

		auto cte = std::make_unique<LogicalMaterializedCTE>(cte_idx, cte_name);
		cte->output_bindings = cte_output_bindings;
		cte->output_names = cte_output_names;
		cte->estimated_cardinality = outer_agg->estimated_cardinality;
		cte->children.push_back(std::move(*match.producer_slot));

		*match.producer_slot = std::move(scan1);
		std::map<BindingKey, ColumnBinding> scan1_map;
		for (size_t i = 0; i < cte_output_bindings.size(); ++i)
		{
			scan1_map[ToBindingKey(cte_output_bindings[i])] =
				ColumnBinding{scan1_idx, ProjectionIndex{i}};
		}
		RemapPlanColumnBindings(outer_join->children[a_side].get(), scan1_map);

		std::map<BindingKey, ColumnBinding> scan2_map;
		scan2_map[ToBindingKey(b_key)] = ColumnBinding{scan2_idx, ProjectionIndex{0}};
		for (size_t i = 0; i < needed_aggs.size(); ++i)
		{
			const size_t cte_pos = inner_agg_to_cte_pos[match.matched_inner_agg_indices[i]];
			scan2_map[{outer_get->table_index.index, needed_aggs[i].second}] =
				ColumnBinding{scan2_idx, ProjectionIndex{cte_pos}};
		}

		outer_join->children[b_side] = std::move(scan2);
		for (auto &cond : outer_join->conditions)
			RemapExpressionBindings(cond.get(), scan2_map);
		if (mid_proj != nullptr)
		{
			for (auto &expr : mid_proj->expressions)
				RemapExpressionBindings(expr.get(), scan2_map);
		}
		for (auto &g : outer_agg->groups)
			RemapExpressionBindings(g.get(), scan2_map);
		for (auto &e : outer_agg->expressions)
			RemapExpressionBindings(e.get(), scan2_map);

		const size_t new_card = std::min(outer_join->estimated_cardinality,
										 std::max<size_t>(1, producer_card));
		outer_join->estimated_cardinality = new_card;
		if (mid_proj != nullptr)
			mid_proj->estimated_cardinality = new_card;
		outer_agg->estimated_cardinality = std::min(outer_agg->estimated_cardinality, new_card);

		cte->children.push_back(std::move(node));
		node = std::move(cte);
		return true;
	}

	return false;
}

OptimizerPass
SelfJoinAggregateRewrite::Pass() const
{
	return OptimizerPass::SELF_JOIN_AGGREGATE_REWRITE;
}

std::unique_ptr<LogicalOperator>
SelfJoinAggregateRewrite::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	return RunTableAllocatingSubtreeRewrite(
		std::move(plan),
		shared_next_table_index_,
		[](std::unique_ptr<LogicalOperator> &sub, size_t &next_table_index) {
			for (int round = 0; round < 4; ++round)
			{
				if (!TryRewriteSelfJoinFilteredAgg(sub, next_table_index))
					break;
			}
		});
}

}  // namespace yaap
