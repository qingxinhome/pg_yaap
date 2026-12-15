#include "logical_utils.hpp"

#include "optimizer/logical_operator.hpp"

#include <sstream>

namespace yaap {

void CollectReferencedTables(Expression* expression, std::set<size_t>& table_indexes) {
    if (!expression) {
        return;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* column_ref = static_cast<BoundColumnRefExpression*>(expression);
            table_indexes.insert(column_ref->binding.table_index.index);
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            for (auto& child : function->children) {
                CollectReferencedTables(child.get(), table_indexes);
            }
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression);
            for (auto& child : aggregate->children) {
                CollectReferencedTables(child.get(), table_indexes);
            }
            if (aggregate->filter_expr) {
                CollectReferencedTables(aggregate->filter_expr.get(), table_indexes);
            }
            for (auto& ok : aggregate->order_by) {
                CollectReferencedTables(ok.expr.get(), table_indexes);
            }
            for (auto& da : aggregate->direct_args) {
                CollectReferencedTables(da.get(), table_indexes);
            }
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            for (auto& child : conjunction->children) {
                CollectReferencedTables(child.get(), table_indexes);
            }
            break;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression);
            for (auto& child : subquery->children) {
                CollectReferencedTables(child.get(), table_indexes);
            }
            break;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            for (auto& chk : c->case_checks) {
                CollectReferencedTables(chk.when_expr.get(), table_indexes);
                CollectReferencedTables(chk.then_expr.get(), table_indexes);
            }
            CollectReferencedTables(c->else_expr.get(), table_indexes);
            break;
        }
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expression);
            CollectReferencedTables(cast->child.get(), table_indexes);
            break;
        }
        default:
            break;
    }
}

void CollectOutputTables(LogicalOperator* op, std::set<size_t>& table_indexes) {
    if (!op) {
        return;
    }

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            table_indexes.insert(get->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_DUMMY: {
            auto* dummy = static_cast<LogicalDummyScan*>(op);
            table_indexes.insert(dummy->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_VALUES: {
            auto* values = static_cast<LogicalValues*>(op);
            table_indexes.insert(values->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* projection = static_cast<LogicalProjection*>(op);
            table_indexes.insert(projection->table_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* aggregate = static_cast<LogicalAggregate*>(op);
            table_indexes.insert(aggregate->group_index.index);
            table_indexes.insert(aggregate->aggregate_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            auto* setop = static_cast<LogicalSetOperation*>(op);
            table_indexes.insert(setop->table_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            if (op->type == LogicalOperatorType::LOGICAL_WINDOW) {
                auto* window = static_cast<LogicalWindow*>(op);
                table_indexes.insert(window->table_index.index);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            auto* delim_get = static_cast<LogicalDelimGet*>(op);
            table_indexes.insert(delim_get->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
            if (op->children.size() == 2) {
                CollectOutputTables(op->children[1].get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
            if (op->children.size() == 3) {
                CollectOutputTables(op->children[2].get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_CTE_REF: {
            auto* cte_ref = static_cast<LogicalCTERef*>(op);
            table_indexes.insert(cte_ref->table_index.index);
            break;
        }
        default:
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            break;
    }
}

bool IsSubset(const std::set<size_t>& candidate, const std::set<size_t>& container) {
    for (auto value : candidate) {
        if (container.find(value) == container.end()) {
            return false;
        }
    }
    return true;
}

void AppendUniqueFilter(std::vector<std::unique_ptr<Expression>>& filters, std::unique_ptr<Expression> expression) {
    if (!expression) {
        return;
    }

    for (const auto& existing : filters) {
        if (existing && existing->Equals(*expression)) {
            return;
        }
    }

    filters.push_back(std::move(expression));
}

void RemapExpressionBindings(Expression* expression,
                             const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements) {
    if (!expression || replacements.empty()) {
        return;
    }
    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* cr = static_cast<BoundColumnRefExpression*>(expression);
            auto it = replacements.find(
                std::make_pair(cr->binding.table_index.index, cr->binding.column_index.index));
            if (it != replacements.end()) {
                cr->binding = it->second;
            }
            return;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<BoundFunctionExpression*>(expression);
            for (auto& ch : fn->children) {
                RemapExpressionBindings(ch.get(), replacements);
            }
            RemapExpressionBindings(fn->filter_expr.get(), replacements);
            return;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<BoundAggregateExpression*>(expression);
            for (auto& ch : agg->children) {
                RemapExpressionBindings(ch.get(), replacements);
            }
            RemapExpressionBindings(agg->filter_expr.get(), replacements);
            for (auto& ok : agg->order_by) {
                RemapExpressionBindings(ok.expr.get(), replacements);
            }
            for (auto& da : agg->direct_args) {
                RemapExpressionBindings(da.get(), replacements);
            }
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conj = static_cast<BoundConjunctionExpression*>(expression);
            for (auto& ch : conj->children) {
                RemapExpressionBindings(ch.get(), replacements);
            }
            return;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* sq = static_cast<BoundSubqueryExpression*>(expression);
            for (auto& ch : sq->children) {
                RemapExpressionBindings(ch.get(), replacements);
            }
            return;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            for (auto& chk : c->case_checks) {
                RemapExpressionBindings(chk.when_expr.get(), replacements);
                RemapExpressionBindings(chk.then_expr.get(), replacements);
            }
            RemapExpressionBindings(c->else_expr.get(), replacements);
            return;
        }
        case ExpressionType::BOUND_CAST:
            RemapExpressionBindings(static_cast<BoundCastExpression*>(expression)->child.get(),
                                    replacements);
            return;
        default:
            return;
    }
}

void RemapPlanColumnBindings(LogicalOperator* op,
                             const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements) {
    if (!op || replacements.empty()) {
        return;
    }
    auto remap_cb = [&](ColumnBinding& cb) {
        auto it = replacements.find(std::make_pair(cb.table_index.index, cb.column_index.index));
        if (it != replacements.end()) {
            cb = it->second;
        }
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            for (auto& e : static_cast<LogicalGet*>(op)->filters) {
                RemapExpressionBindings(e.get(), replacements);
            }
            break;
        case LogicalOperatorType::LOGICAL_VALUES:
            for (auto& r : static_cast<LogicalValues*>(op)->rows) {
                for (auto& e : r) {
                    RemapExpressionBindings(e.get(), replacements);
                }
            }
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            for (auto& e : static_cast<LogicalFilter*>(op)->expressions) {
                RemapExpressionBindings(e.get(), replacements);
            }
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            for (auto& e : static_cast<LogicalProjection*>(op)->expressions) {
                RemapExpressionBindings(e.get(), replacements);
            }
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* agg = static_cast<LogicalAggregate*>(op);
            for (auto& e : agg->groups) {
                RemapExpressionBindings(e.get(), replacements);
            }
            for (auto& e : agg->expressions) {
                RemapExpressionBindings(e.get(), replacements);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            for (auto& e : j->conditions) {
                RemapExpressionBindings(e.get(), replacements);
            }
            if (op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
                for (auto& cb : static_cast<LogicalDependentJoin*>(op)->correlated_columns) {
                    remap_cb(cb);
                }
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER:
            for (auto& o : static_cast<LogicalOrder*>(op)->orders) {
                RemapExpressionBindings(o.expression.get(), replacements);
            }
            break;
        case LogicalOperatorType::LOGICAL_DISTINCT:
            for (auto& e : static_cast<LogicalDistinct*>(op)->expressions) {
                RemapExpressionBindings(e.get(), replacements);
            }
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* win = static_cast<LogicalWindow*>(op);
            for (auto& e : win->partitions) {
                RemapExpressionBindings(e.get(), replacements);
            }
            for (auto& o : win->orders) {
                RemapExpressionBindings(o.expression.get(), replacements);
            }
            for (auto& w : win->window_exprs) {
                for (auto& a : w.args) {
                    RemapExpressionBindings(a.get(), replacements);
                }
                RemapExpressionBindings(w.filter_expr.get(), replacements);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* lim = static_cast<LogicalLimit*>(op);
            RemapExpressionBindings(lim->limit_count.get(), replacements);
            RemapExpressionBindings(lim->limit_offset.get(), replacements);
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            RemapExpressionBindings(static_cast<LogicalExpandRows*>(op)->repeat_count.get(),
                                    replacements);
            break;
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            auto* dg = static_cast<LogicalDelimGet*>(op);
            for (auto& cb : dg->outer_bindings) {
                remap_cb(cb);
            }
            for (auto& cb : dg->correlated_columns) {
                remap_cb(cb);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            for (auto& cb : static_cast<LogicalMaterializedCTE*>(op)->output_bindings) {
                remap_cb(cb);
            }
            break;
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
            auto* rec = static_cast<LogicalRecursiveCTE*>(op);
            for (auto& cb : rec->output_bindings) {
                remap_cb(cb);
            }
            for (auto& cb : rec->recursive_output_bindings) {
                remap_cb(cb);
            }
            break;
        }
        default:
            break;
    }
    for (auto& ch : op->children) {
        RemapPlanColumnBindings(ch.get(), replacements);
    }
}

} // namespace yaap
