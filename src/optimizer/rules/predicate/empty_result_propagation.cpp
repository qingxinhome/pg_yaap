#include "optimizer/rules/predicate/empty_result_propagation.hpp"

#include "optimizer/analysis/logical_properties.hpp"

#include <memory>

namespace yaap {

void
ForceSubtreeScansEmpty(LogicalOperator *op)
{
	if (!op)
		return;
	op->estimated_cardinality = 0;
	if (op->type == LogicalOperatorType::LOGICAL_GET)
	{
		auto *get = static_cast<LogicalGet *>(op);
		get->filters.clear();
		get->filters.push_back(
			std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
		return;
	}
	if (op->type == LogicalOperatorType::LOGICAL_FILTER)
	{
		auto *filter = static_cast<LogicalFilter *>(op);
		filter->expressions.clear();
		filter->expressions.push_back(
			std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
	}
	if (op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
	{
		auto *agg = static_cast<LogicalAggregate *>(op);
		if (agg->groups.empty())
		{
			/* Scalar aggregation over empty input still emits 1 summary row;
			 * empty its input subtree without zeroing the aggregate's output. */
			op->estimated_cardinality = 1;
			if (!op->children.empty())
				ForceSubtreeScansEmpty(op->children[0].get());
			return;
		}
	}
	for (auto &ch : op->children)
		ForceSubtreeScansEmpty(ch.get());
}

void
ForceSubtreeScansEmptyIfSafe(LogicalOperator *op)
{
	if (!op)
		return;
	if (IsSubtreeStaticallyEmpty(op) || IsSubplanGuaranteedNonThrowing(op))
		ForceSubtreeScansEmpty(op);
}

void
PropagateEmptySubtreesIfSafe(LogicalOperator *op)
{
	if (!op)
		return;
	for (auto &ch : op->children)
		PropagateEmptySubtreesIfSafe(ch.get());

	if (op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
		op->children.size() == 2 && op->children[0] && op->children[1])
	{
		if (IsSubtreeStaticallyEmpty(op->children[0].get()) ||
			IsSubtreeStaticallyEmpty(op->children[1].get()))
		{
			ForceSubtreeScansEmptyIfSafe(op->children[0].get());
			ForceSubtreeScansEmptyIfSafe(op->children[1].get());
			op->estimated_cardinality = 0;
		}
	}
	else if ((op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
			  op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
			  op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
			 op->children.size() == 2 && op->children[0] && op->children[1])
	{
		auto *j = static_cast<LogicalComparisonJoin *>(op);
		if ((j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) &&
			IsSubtreeStaticallyEmpty(op))
		{
			ForceSubtreeScansEmptyIfSafe(j->children[0].get());
			ForceSubtreeScansEmptyIfSafe(j->children[1].get());
			op->estimated_cardinality = 0;
		}
		else if ((j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI) &&
				 IsSubtreeStaticallyEmpty(j->children[0].get()))
		{
			ForceSubtreeScansEmptyIfSafe(j->children[1].get());
			op->estimated_cardinality = 0;
		}
		else if (j->join_type == JOIN_RIGHT &&
				 IsSubtreeStaticallyEmpty(j->children[1].get()))
		{
			ForceSubtreeScansEmptyIfSafe(j->children[0].get());
			op->estimated_cardinality = 0;
		}
	}
}

}  // namespace yaap
