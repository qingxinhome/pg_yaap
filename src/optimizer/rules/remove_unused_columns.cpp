#include "optimizer_core.hpp"

#include "expression/expression.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/logical/logical_utils.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>

namespace yaap {

namespace {

using BindingKey = std::pair<size_t, size_t>;

BindingKey ToBindingKey(const ColumnBinding &binding) {
    return std::make_pair(binding.table_index.index, binding.column_index.index);
}

void AddBinding(const ColumnBinding &binding, std::set<BindingKey> &out) {
    out.insert(ToBindingKey(binding));
}

void CollectExpressionBindings(Expression *expression, std::set<BindingKey> &out) {
    if (!expression) {
        return;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto *column = static_cast<BoundColumnRefExpression *>(expression);
            AddBinding(column->binding, out);
            return;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto *function = static_cast<BoundFunctionExpression *>(expression);
            for (auto &child : function->children) {
                CollectExpressionBindings(child.get(), out);
            }
            CollectExpressionBindings(function->filter_expr.get(), out);
            return;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto *aggregate = static_cast<BoundAggregateExpression *>(expression);
            for (auto &child : aggregate->children) {
                CollectExpressionBindings(child.get(), out);
            }
            if (aggregate->filter_expr) {
                CollectExpressionBindings(aggregate->filter_expr.get(), out);
            }
            for (auto &ok : aggregate->order_by) {
                CollectExpressionBindings(ok.expr.get(), out);
            }
            for (auto &da : aggregate->direct_args) {
                CollectExpressionBindings(da.get(), out);
            }
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto *conjunction = static_cast<BoundConjunctionExpression *>(expression);
            for (auto &child : conjunction->children) {
                CollectExpressionBindings(child.get(), out);
            }
            return;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto *subquery = static_cast<BoundSubqueryExpression *>(expression);
            for (auto &child : subquery->children) {
                CollectExpressionBindings(child.get(), out);
            }
            return;
        }
        case ExpressionType::BOUND_CASE: {
            auto *c = static_cast<BoundCaseExpression *>(expression);
            for (auto &chk : c->case_checks) {
                CollectExpressionBindings(chk.when_expr.get(), out);
                CollectExpressionBindings(chk.then_expr.get(), out);
            }
            CollectExpressionBindings(c->else_expr.get(), out);
            return;
        }
        case ExpressionType::BOUND_CAST: {
            CollectExpressionBindings(static_cast<BoundCastExpression *>(expression)->child.get(), out);
            return;
        }
        default:
            return;
    }
}

template <class T>
void CollectExpressionListBindings(const std::vector<std::unique_ptr<T>> &expressions, std::set<BindingKey> &out) {
    for (const auto &expression : expressions) {
        CollectExpressionBindings(expression.get(), out);
    }
}

void CollectOrderBindings(const std::vector<OrderByNode> &orders, std::set<BindingKey> &out) {
    for (const auto &order : orders) {
        CollectExpressionBindings(order.expression.get(), out);
    }
}

bool WindowClausesMayThrow(const LogicalWindow &window) {
    auto is_safe_expr = [](const Expression *e) {
        return core::IsGuaranteedNonThrowingExpr(
            e, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
    };
    for (const auto &p : window.partitions) {
        if (!is_safe_expr(p.get())) {
            return true;
        }
    }
    for (const auto &o : window.orders) {
        if (!is_safe_expr(o.expression.get())) {
            return true;
        }
    }
    return false;
}

bool WindowExprMayThrow(const WindowExprNode &we) {
    auto is_safe_expr = [](const Expression *e) {
        return core::IsGuaranteedNonThrowingExpr(
            e, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
    };
    const bool kind_safe =
        we.kind == WindowFunctionKind::ROW_NUMBER ||
        we.kind == WindowFunctionKind::RANK ||
        we.kind == WindowFunctionKind::DENSE_RANK ||
        we.kind == WindowFunctionKind::PERCENT_RANK ||
        we.kind == WindowFunctionKind::CUME_DIST ||
        we.kind == WindowFunctionKind::COUNT ||
        we.kind == WindowFunctionKind::COUNT_STAR ||
        we.kind == WindowFunctionKind::MIN ||
        we.kind == WindowFunctionKind::MAX ||
        we.kind == WindowFunctionKind::FIRST_VALUE ||
        we.kind == WindowFunctionKind::LAST_VALUE ||
        we.kind == WindowFunctionKind::LAG ||
        we.kind == WindowFunctionKind::LEAD;
    const bool has_range_offset =
        (we.frame_mode == WindowFrameMode::RANGE) &&
        (we.frame_start == WindowFrameBound::OFFSET_PRECEDING ||
         we.frame_start == WindowFrameBound::OFFSET_FOLLOWING ||
         we.frame_end == WindowFrameBound::OFFSET_PRECEDING ||
         we.frame_end == WindowFrameBound::OFFSET_FOLLOWING);
    if (!kind_safe || has_range_offset || !is_safe_expr(we.filter_expr.get())) {
        return true;
    }
    for (const auto &a : we.args) {
        if (!is_safe_expr(a.get())) {
            return true;
        }
    }
    return false;
}

bool ProjectionExprRefsThrowingWindow(const Expression *expr, const LogicalOperator *child) {
    if (!expr || !child) {
        return false;
    }
    const LogicalOperator *cur = child;
    while (cur != nullptr &&
           (cur->type == LogicalOperatorType::LOGICAL_FILTER ||
            cur->type == LogicalOperatorType::LOGICAL_ORDER ||
            cur->type == LogicalOperatorType::LOGICAL_LIMIT ||
            cur->type == LogicalOperatorType::LOGICAL_DISTINCT) &&
           cur->children.size() == 1 && cur->children[0]) {
        cur = cur->children[0].get();
    }
    if (!cur || cur->type != LogicalOperatorType::LOGICAL_WINDOW) {
        return false;
    }
    const auto &win = static_cast<const LogicalWindow &>(*cur);
    std::set<BindingKey> refs;
    CollectExpressionBindings(const_cast<Expression *>(expr), refs);
    const bool clauses_may_throw = WindowClausesMayThrow(win);
    for (const auto &rk : refs) {
        if (rk.first == win.table_index.index && rk.second < win.window_exprs.size()) {
            if (clauses_may_throw || WindowExprMayThrow(win.window_exprs[rk.second])) {
                return true;
            }
        }
    }
    return false;
}

void CollectSubtreeExpressionBindings(const LogicalOperator *op, std::set<BindingKey> &out) {
    if (!op) {
        return;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            CollectExpressionListBindings(static_cast<const LogicalGet *>(op)->filters, out);
            break;
        case LogicalOperatorType::LOGICAL_VALUES:
            for (const auto &row : static_cast<const LogicalValues *>(op)->rows) {
                CollectExpressionListBindings(row, out);
            }
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            CollectExpressionListBindings(static_cast<const LogicalFilter *>(op)->expressions, out);
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            CollectExpressionListBindings(static_cast<const LogicalProjection *>(op)->expressions, out);
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto *agg = static_cast<const LogicalAggregate *>(op);
            CollectExpressionListBindings(agg->groups, out);
            CollectExpressionListBindings(agg->expressions, out);
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
            CollectExpressionListBindings(static_cast<const LogicalComparisonJoin *>(op)->conditions, out);
            break;
        case LogicalOperatorType::LOGICAL_ORDER:
            CollectOrderBindings(static_cast<const LogicalOrder *>(op)->orders, out);
            break;
        case LogicalOperatorType::LOGICAL_DISTINCT:
            CollectExpressionListBindings(static_cast<const LogicalDistinct *>(op)->expressions, out);
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto *win = static_cast<const LogicalWindow *>(op);
            CollectExpressionListBindings(win->partitions, out);
            CollectOrderBindings(win->orders, out);
            for (const auto &wexpr : win->window_exprs) {
                CollectExpressionListBindings(wexpr.args, out);
                CollectExpressionBindings(wexpr.filter_expr.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto *lim = static_cast<const LogicalLimit *>(op);
            CollectExpressionBindings(lim->limit_count.get(), out);
            CollectExpressionBindings(lim->limit_offset.get(), out);
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            CollectExpressionBindings(static_cast<const LogicalExpandRows *>(op)->repeat_count.get(), out);
            break;
        case LogicalOperatorType::LOGICAL_DELIM_GET:
            for (const auto &b : static_cast<const LogicalDelimGet *>(op)->outer_bindings) {
                AddBinding(b, out);
            }
            for (const auto &b : static_cast<const LogicalDelimGet *>(op)->correlated_columns) {
                AddBinding(b, out);
            }
            break;
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            for (const auto &b : static_cast<const LogicalMaterializedCTE *>(op)->output_bindings) {
                AddBinding(b, out);
            }
            break;
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
            const auto *rec = static_cast<const LogicalRecursiveCTE *>(op);
            for (const auto &b : rec->output_bindings) AddBinding(b, out);
            for (const auto &b : rec->recursive_output_bindings) AddBinding(b, out);
            break;
        }
        default:
            break;
    }
    if (op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        for (const auto &b : static_cast<const LogicalDependentJoin *>(op)->correlated_columns) {
            AddBinding(b, out);
        }
    }
    for (const auto &ch : op->children) {
        CollectSubtreeExpressionBindings(ch.get(), out);
    }
}

bool ContainsBinding(const std::set<BindingKey> &required, const ColumnBinding &binding) {
    return required.find(ToBindingKey(binding)) != required.end();
}

std::set<size_t> OutputTablesOf(LogicalOperator *op) {
    std::set<size_t> tables;
    CollectOutputTables(op, tables);
    return tables;
}

void AddBindingsForTables(const std::set<BindingKey> &required,
                          const std::set<size_t> &tables,
                          std::set<BindingKey> &out) {
    for (const auto &entry : required) {
        if (tables.find(entry.first) != tables.end()) {
            out.insert(entry);
        }
    }
}

bool SubtreeHasExternalDelimGet(const LogicalOperator *op, const std::set<size_t> &local_left_tables) {
    if (!op) {
        return false;
    }
    if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET) {
        const auto *dg = static_cast<const LogicalDelimGet *>(op);
        if (dg->outer_bindings.empty()) {
            return true;
        }
        for (const auto &b : dg->outer_bindings) {
            if (local_left_tables.find(b.table_index.index) == local_left_tables.end()) {
                return true;
            }
        }
        return false;
    }
    for (const auto &ch : op->children) {
        if (SubtreeHasExternalDelimGet(ch.get(), local_left_tables)) {
            return true;
        }
    }
    return false;
}

void PruneRequiredColumns(std::unique_ptr<LogicalOperator> &op_ptr,
                          const std::set<BindingKey> &required,
                          bool all_outputs_required,
                          bool allow_unsafe_single_prune = false) {
    if (!op_ptr) {
        return;
    }
    LogicalOperator &op = *op_ptr;
    switch (op.type) {
        case LogicalOperatorType::LOGICAL_GET: {
            auto &get = static_cast<LogicalGet &>(op);
            if (all_outputs_required) {
                get.projected_columns.clear();
                return;
            }

            std::set<size_t> selected;
            for (const auto &entry : required) {
                if (entry.first == get.table_index.index) {
                    selected.insert(entry.second);
                }
            }
            for (const auto &filter : get.filters) {
                std::set<BindingKey> filter_refs;
                CollectExpressionBindings(filter.get(), filter_refs);
                for (const auto &entry : filter_refs) {
                    if (entry.first == get.table_index.index) {
                        selected.insert(entry.second);
                    }
                }
            }

            if (selected.empty()) {
                selected.insert(0);
            }

            get.projected_columns.clear();
            get.projected_columns.reserve(selected.size());
            for (size_t column_idx : selected) {
                get.projected_columns.push_back(ProjectionIndex{column_idx});
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_DUMMY:
            return;
        case LogicalOperatorType::LOGICAL_VALUES: {
            auto &values = static_cast<LogicalValues &>(op);
            if (all_outputs_required || values.output_types.empty()) {
                values.projected_columns.clear();
                return;
            }
            std::set<size_t> selected;
            for (const auto &entry : required) {
                if (entry.first == values.table_index.index && entry.second < values.output_types.size()) {
                    selected.insert(entry.second);
                }
            }
            if (selected.empty()) {
                selected.insert(0);
            }
            values.projected_columns.clear();
            values.projected_columns.reserve(selected.size());
            for (size_t column_idx : selected) {
                values.projected_columns.push_back(ProjectionIndex{column_idx});
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            if (op.children.empty()) {
                return;
            }
            std::set<BindingKey> child_required = required;
            auto &filter = static_cast<LogicalFilter &>(op);
            CollectExpressionListBindings(filter.expressions, child_required);
            PruneRequiredColumns(op.children[0], child_required, all_outputs_required, allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            if (op.children.empty()) {
                return;
            }
            auto &projection = static_cast<LogicalProjection &>(op);
            std::set<BindingKey> child_required;
            for (size_t idx = 0; idx < projection.expressions.size(); ++idx) {
                ColumnBinding output_binding{projection.table_index, ProjectionIndex{idx}};
                if (all_outputs_required || ContainsBinding(required, output_binding)) {
                    CollectExpressionBindings(projection.expressions[idx].get(), child_required);
                } else if (projection.expressions[idx] &&
                           projection.expressions[idx]->type != ExpressionType::BOUND_CONSTANT &&
                           projection.expressions[idx]->return_type.IsValid()) {
                    if (projection.preserve_throwing_expressions &&
                        (projection.pinned_expression_indices.count(idx) > 0 ||
                         !core::IsGuaranteedNonThrowingExpr(
                             projection.expressions[idx].get(),
                             /*allow_window_ref=*/true,
                             /*allow_single_table_i16_sum_i64=*/false) ||
                         ProjectionExprRefsThrowingWindow(
                             projection.expressions[idx].get(),
                             projection.children[0].get()))) {
                        CollectExpressionBindings(projection.expressions[idx].get(), child_required);
                    } else {
                        projection.expressions[idx] = std::make_unique<BoundConstantExpression>(
                            core::Value::Null(projection.expressions[idx]->return_type));
                    }
                }
            }
            PruneRequiredColumns(op.children[0], child_required, false, allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            if (op.children.empty()) {
                return;
            }
            auto &aggregate = static_cast<LogicalAggregate &>(op);
            std::set<BindingKey> child_required;
            for (size_t idx = 0; idx < aggregate.groups.size(); ++idx) {
                CollectExpressionBindings(aggregate.groups[idx].get(), child_required);
            }
            for (size_t idx = 0; idx < aggregate.expressions.size(); ++idx) {
                CollectExpressionBindings(aggregate.expressions[idx].get(), child_required);
            }
            PruneRequiredColumns(op.children[0], child_required, false, allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
            if (op.children.size() != 2) {
                return;
            }

            std::set<BindingKey> left_required;
            std::set<BindingKey> right_required;
            const std::set<size_t> left_tables = OutputTablesOf(op.children[0].get());
            const std::set<size_t> right_tables = OutputTablesOf(op.children[1].get());

            if (all_outputs_required) {
                PruneRequiredColumns(op.children[0], left_required, true, allow_unsafe_single_prune);
                PruneRequiredColumns(op.children[1], right_required, true, allow_unsafe_single_prune);
                return;
            }

            AddBindingsForTables(required, left_tables, left_required);
            bool right_outputs_exposed = true;
            if (op.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
                const auto &join_meta = static_cast<const LogicalComparisonJoin &>(op);
                if (join_meta.join_type == JOIN_SEMI ||
                    join_meta.join_type == JOIN_ANTI ||
                    join_meta.join_type == JOIN_MARK) {
                    right_outputs_exposed = false;
                }
            }
            if (right_outputs_exposed) {
                AddBindingsForTables(required, right_tables, right_required);
            }

            if (op.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
                auto &join = static_cast<LogicalComparisonJoin &>(op);
                if (join.join_type == JOIN_SINGLE && !join.has_mark_index && right_required.empty()) {
                    const bool is_delim = (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
                    const std::set<size_t> owned_outer = is_delim ? left_tables : std::set<size_t>{};
                    auto is_at_most_one_row = [](const LogicalOperator *sub) noexcept -> bool {
                        while (sub != nullptr) {
                            switch (sub->type) {
                                case LogicalOperatorType::LOGICAL_PROJECTION:
                                case LogicalOperatorType::LOGICAL_FILTER:
                                case LogicalOperatorType::LOGICAL_ORDER:
                                    if (sub->children.size() != 1 || !sub->children[0]) return false;
                                    sub = sub->children[0].get();
                                    continue;
                                case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
                                    if (sub->children.size() != 2 || !sub->children[1]) return false;
                                    sub = sub->children[1].get();
                                    continue;
                                case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
                                    return static_cast<const LogicalAggregate *>(sub)->groups.empty();
                                case LogicalOperatorType::LOGICAL_DUMMY:
                                    return true;
                                case LogicalOperatorType::LOGICAL_VALUES:
                                    return static_cast<const LogicalValues *>(sub)->rows.size() <= 1;
                                case LogicalOperatorType::LOGICAL_LIMIT: {
                                    const auto *lim = static_cast<const LogicalLimit *>(sub);
                                    if (lim->limit_with_ties || !lim->limit_count) return false;
                                    const Expression *lc = lim->limit_count.get();
                                    while (lc && lc->type == ExpressionType::BOUND_CAST &&
                                           lc->return_type.IsIntegral()) {
                                        lc = static_cast<const BoundCastExpression *>(lc)->child.get();
                                    }
                                    if (!lc || lc->type != ExpressionType::BOUND_CONSTANT) return false;
                                    const auto *c = static_cast<const BoundConstantExpression *>(lc);
                                    if (c->IsNull() ||
                                        (c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0)) {
                                        return false;
                                    }
                                    if (c->val.HasInt64()) {
                                        return c->val.GetInt64() >= 0 && c->val.GetInt64() <= 1;
                                    }
                                    char *endp = nullptr;
                                    errno = 0;
                                    const long long lv = std::strtoll(c->Text().c_str(), &endp, 10);
                                    return errno == 0 && endp != c->Text().c_str() &&
                                           *endp == '\0' && lv >= 0 && lv <= 1;
                                }
                                default:
                                    return false;
                            }
                        }
                        return false;
                    };
                    auto is_non_throwing_subplan = [](auto &&self, const LogicalOperator *sub) noexcept -> bool {
                        if (!sub) return true;
                        auto expr_safe = [](const Expression *e) noexcept {
                            return core::IsGuaranteedNonThrowingExpr(e, true, false);
                        };
                        auto vec_safe = [&](const std::vector<std::unique_ptr<Expression>> &v) noexcept {
                            for (const auto &e : v) {
                                if (!expr_safe(e.get())) return false;
                            }
                            return true;
                        };
                        switch (sub->type) {
                            case LogicalOperatorType::LOGICAL_GET:
                                if (!vec_safe(static_cast<const LogicalGet *>(sub)->filters)) return false;
                                break;
                            case LogicalOperatorType::LOGICAL_FILTER:
                                if (!vec_safe(static_cast<const LogicalFilter *>(sub)->expressions)) return false;
                                break;
                            case LogicalOperatorType::LOGICAL_PROJECTION:
                                if (!vec_safe(static_cast<const LogicalProjection *>(sub)->expressions)) return false;
                                break;
                            case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
                                const auto *agg = static_cast<const LogicalAggregate *>(sub);
                                if (!vec_safe(agg->groups) || !vec_safe(agg->expressions)) return false;
                                break;
                            }
                            case LogicalOperatorType::LOGICAL_ORDER:
                                for (const auto &o : static_cast<const LogicalOrder *>(sub)->orders) {
                                    if (!expr_safe(o.expression.get())) return false;
                                }
                                break;
                            case LogicalOperatorType::LOGICAL_LIMIT: {
                                const auto *lim = static_cast<const LogicalLimit *>(sub);
                                if (!expr_safe(lim->limit_count.get()) || !expr_safe(lim->limit_offset.get())) {
                                    return false;
                                }
                                break;
                            }
                            case LogicalOperatorType::LOGICAL_VALUES:
                                for (const auto &r : static_cast<const LogicalValues *>(sub)->rows) {
                                    if (!vec_safe(r)) return false;
                                }
                                break;
                            case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
                            case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
                            case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
                                const auto *j = static_cast<const LogicalComparisonJoin *>(sub);
                                if (j->join_type == JOIN_SINGLE || !vec_safe(j->conditions)) return false;
                                break;
                            }
                            case LogicalOperatorType::LOGICAL_DUMMY:
                            case LogicalOperatorType::LOGICAL_DELIM_GET:
                            case LogicalOperatorType::LOGICAL_CTE_REF:
                            case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
                            case LogicalOperatorType::LOGICAL_SET_OPERATION:
                            case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
                                break;
                            default:
                                return false;
                        }
                        for (const auto &ch : sub->children) {
                            if (!self(self, ch.get())) return false;
                        }
                        return true;
                    };
                    if (!SubtreeHasExternalDelimGet(op.children[1].get(), owned_outer) &&
                        (allow_unsafe_single_prune ||
                         (is_at_most_one_row(op.children[1].get()) &&
                          is_non_throwing_subplan(is_non_throwing_subplan, op.children[1].get())))) {
                        auto kept_left = std::move(op.children[0]);
                        op_ptr = std::move(kept_left);
                        PruneRequiredColumns(op_ptr, left_required, false, allow_unsafe_single_prune);
                        return;
                    }
                    /* Surviving unreferenced JOIN_SINGLE must retain its scalar output
                     * expression so any side-effect/error inside the scalar subquery's
                     * SELECT list still executes just like PostgreSQL's SubPlan. */
                    for (LogicalOperator *cur = op.children[1].get(); cur != nullptr; ) {
                        if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
                            static_cast<LogicalProjection *>(cur)->preserve_throwing_expressions = true;
                            break;
                        }
                        if ((cur->type == LogicalOperatorType::LOGICAL_LIMIT ||
                             cur->type == LogicalOperatorType::LOGICAL_ORDER ||
                             cur->type == LogicalOperatorType::LOGICAL_FILTER) &&
                            cur->children.size() == 1) {
                            cur = cur->children[0].get();
                            continue;
                        }
                        break;
                    }
                }
            }

            if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
                op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
                auto &join = static_cast<LogicalComparisonJoin &>(op);
                std::set<BindingKey> cond_bindings;
                CollectExpressionListBindings(join.conditions, cond_bindings);
                AddBindingsForTables(cond_bindings, left_tables, left_required);
                AddBindingsForTables(cond_bindings, right_tables, right_required);
                if ((op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                     op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
                    !join.dependent) {
                    auto &dependent = static_cast<LogicalDependentJoin &>(op);
                    for (const auto &binding : dependent.correlated_columns) {
                        AddBinding(binding, left_required);
                    }
                }
            }

            /* Prune the inner child first so any dead outer column references in
             * unused LATERAL/EXISTS targetList expressions are eliminated before
             * determining which outer columns are still required from children[0]. */
            const bool preserve_single_rhs_outputs =
                (op.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
                 static_cast<const LogicalComparisonJoin &>(op).join_type == JOIN_SINGLE &&
                 right_required.empty());
            PruneRequiredColumns(op.children[1], right_required, preserve_single_rhs_outputs, allow_unsafe_single_prune);
            if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
                (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
                 static_cast<const LogicalComparisonJoin &>(op).dependent)) {
                std::set<BindingKey> surviving_right_refs;
                CollectSubtreeExpressionBindings(op.children[1].get(), surviving_right_refs);
                AddBindingsForTables(surviving_right_refs, left_tables, left_required);
                if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
                    static_cast<LogicalComparisonJoin &>(op).dependent) {
                    auto &dependent = static_cast<LogicalDependentJoin &>(op);
                    dependent.correlated_columns.erase(
                        std::remove_if(dependent.correlated_columns.begin(),
                                       dependent.correlated_columns.end(),
                                       [&](const ColumnBinding &b) {
                                           return left_tables.count(b.table_index.index) > 0 &&
                                                  !ContainsBinding(surviving_right_refs, b);
                                       }),
                        dependent.correlated_columns.end());
                }
            }
            PruneRequiredColumns(op.children[0], left_required, false, allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            if (op.children.empty()) {
                return;
            }
            std::set<BindingKey> child_required = required;
            auto &order = static_cast<LogicalOrder &>(op);
            CollectOrderBindings(order.orders, child_required);
            PruneRequiredColumns(op.children[0], child_required, all_outputs_required, allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            if (op.children.empty()) {
                return;
            }
            std::set<BindingKey> child_required = required;
            auto &distinct = static_cast<LogicalDistinct &>(op);
            CollectExpressionListBindings(distinct.expressions, child_required);
            PruneRequiredColumns(op.children[0], child_required,
                                 all_outputs_required || distinct.expressions.empty(),
                                 allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            if (op.children.empty()) {
                return;
            }
            auto &window = static_cast<LogicalWindow &>(op);
            auto child_needs_window_pullup_barrier = [](auto &&self, const LogicalOperator *sub) -> bool {
                if (!sub) return false;
                auto expr_may_be_static_false = [](auto &&eself, const Expression *e) -> bool {
                    if (!e) return false;
                    if (e->type == ExpressionType::BOUND_CONSTANT) {
                        const auto *c = static_cast<const BoundConstantExpression *>(e);
                        if (!c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0) {
                            return false;
                        }
                        if (c->IsNull()) return true;
                        if (c->return_type.id == core::LogicalTypeId::BOOLEAN) {
                            if (c->val.HasInt64()) return c->val.GetInt64() == 0;
                            const std::string &t = c->Text();
                            return t == "false" || t == "FALSE" || t == "f" || t == "0";
                        }
                        return false;
                    }
                    if (e->type == ExpressionType::BOUND_CONJUNCTION) {
                        const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
                        if (conj->conjunction_kind == ConjunctionKind::AND) {
                            for (const auto &ch : conj->children) {
                                if (eself(eself, ch.get())) return true;
                            }
                        } else if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty()) {
                            for (const auto &ch : conj->children) {
                                if (!eself(eself, ch.get())) return false;
                            }
                            return true;
                        }
                        return false;
                    }
                    if (e->type == ExpressionType::BOUND_FUNCTION) {
                        const auto *fn = static_cast<const BoundFunctionExpression *>(e);
                        if (fn->children.size() == 2 && fn->children[0] && fn->children[1]) {
                            const bool both_const =
                                fn->children[0]->type == ExpressionType::BOUND_CONSTANT &&
                                fn->children[1]->type == ExpressionType::BOUND_CONSTANT;
                            const bool both_same_col =
                                (fn->function_name == "<" || fn->function_name == ">" ||
                                 fn->function_name == "<>" || fn->function_name == "!=") &&
                                fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF &&
                                fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF &&
                                static_cast<const BoundColumnRefExpression *>(fn->children[0].get())->binding ==
                                    static_cast<const BoundColumnRefExpression *>(fn->children[1].get())->binding;
                            if (both_const || both_same_col) return true;
                        }
                    }
                    return false;
                };
                switch (sub->type) {
                    case LogicalOperatorType::LOGICAL_DUMMY:
                        return false;
                    case LogicalOperatorType::LOGICAL_VALUES:
                        return static_cast<const LogicalValues *>(sub)->rows.empty();
                    case LogicalOperatorType::LOGICAL_LIMIT:
                    case LogicalOperatorType::LOGICAL_WINDOW:
                    case LogicalOperatorType::LOGICAL_DISTINCT:
                    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
                    case LogicalOperatorType::LOGICAL_SET_OPERATION:
                        return false;
                    case LogicalOperatorType::LOGICAL_FILTER:
                    case LogicalOperatorType::LOGICAL_GET: {
                        const auto &exprs = (sub->type == LogicalOperatorType::LOGICAL_FILTER)
                            ? static_cast<const LogicalFilter *>(sub)->expressions
                            : static_cast<const LogicalGet *>(sub)->filters;
                        struct ColIntBounds {
                            bool has_eq = false;
                            int64_t eq_val = 0;
                            bool has_min = false;
                            int64_t min_incl = 0;
                            bool has_max = false;
                            int64_t max_incl = 0;
                            std::vector<int64_t> ne_vals;
                        };
                        struct ColStrBounds {
                            bool has_eq = false;
                            std::string eq_val;
                            std::vector<std::string> ne_vals;
                        };
                        std::map<BindingKey, ColIntBounds> int_bounds;
                        std::map<BindingKey, ColStrBounds> str_bounds;
                        auto check_contradiction = [&](auto &&cself, const Expression *e) -> bool {
                            if (!e) return false;
                            if (expr_may_be_static_false(expr_may_be_static_false, e)) return true;
                            if (e->type == ExpressionType::BOUND_CONJUNCTION) {
                                const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
                                if (conj->conjunction_kind == ConjunctionKind::AND) {
                                    for (const auto &ch : conj->children) {
                                        if (cself(cself, ch.get())) return true;
                                    }
                                }
                                return false;
                            }
                            if (e->type != ExpressionType::BOUND_FUNCTION) return false;
                            const auto *fn = static_cast<const BoundFunctionExpression *>(e);
                            if (fn->children.size() != 2 || !fn->children[0] || !fn->children[1]) return false;
                            const BoundColumnRefExpression *col = nullptr;
                            const BoundConstantExpression *con = nullptr;
                            std::string op = fn->function_name;
                            if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF &&
                                fn->children[1]->type == ExpressionType::BOUND_CONSTANT) {
                                col = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
                                con = static_cast<const BoundConstantExpression *>(fn->children[1].get());
                            } else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF &&
                                       fn->children[0]->type == ExpressionType::BOUND_CONSTANT) {
                                col = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
                                con = static_cast<const BoundConstantExpression *>(fn->children[0].get());
                                if (op == "<") op = ">";
                                else if (op == "<=") op = ">=";
                                else if (op == ">") op = "<";
                                else if (op == ">=") op = "<=";
                            }
                            if (!col || !con) return false;
                            if (!con->IsNull() && con->Text().size() >= 6 &&
                                con->Text().compare(0, 6, "param$") == 0)
                                return false;
                            if (con->IsNull()) {
                                return op == "=" || op == "<>" || op == "!=" ||
                                       op == "<" || op == "<=" || op == ">" || op == ">=";
                            }
                            const BindingKey key = ToBindingKey(col->binding);
                            if (col->return_type.IsIntegral() &&
                                col->return_type.id != core::LogicalTypeId::BOOLEAN &&
                                con->val.HasInt64()) {
                                const int64_t cv = con->val.GetInt64();
                                auto &b = int_bounds[key];
                                if (op == "=") {
                                    if (b.has_eq && b.eq_val != cv) return true;
                                    b.has_eq = true;
                                    b.eq_val = cv;
                                } else if (op == "<>" || op == "!=") {
                                    b.ne_vals.push_back(cv);
                                } else if (op == "<") {
                                    if (cv == std::numeric_limits<int64_t>::min()) return true;
                                    b.max_incl = b.has_max ? std::min(b.max_incl, cv - 1) : (cv - 1);
                                    b.has_max = true;
                                } else if (op == "<=") {
                                    b.max_incl = b.has_max ? std::min(b.max_incl, cv) : cv;
                                    b.has_max = true;
                                } else if (op == ">") {
                                    if (cv == std::numeric_limits<int64_t>::max()) return true;
                                    b.min_incl = b.has_min ? std::max(b.min_incl, cv + 1) : (cv + 1);
                                    b.has_min = true;
                                } else if (op == ">=") {
                                    b.min_incl = b.has_min ? std::max(b.min_incl, cv) : cv;
                                    b.has_min = true;
                                } else {
                                    return false;
                                }
                                if (b.has_min && b.has_max && b.min_incl > b.max_incl) return true;
                                if (b.has_eq) {
                                    if ((b.has_min && b.eq_val < b.min_incl) ||
                                        (b.has_max && b.eq_val > b.max_incl))
                                        return true;
                                    for (int64_t nv : b.ne_vals)
                                        if (nv == b.eq_val) return true;
                                }
                                if (b.has_min && b.has_max && b.min_incl == b.max_incl) {
                                    for (int64_t nv : b.ne_vals)
                                        if (nv == b.min_incl) return true;
                                }
                            } else if (col->return_type.IsStringLike()) {
                                auto &b = str_bounds[key];
                                if (op == "=") {
                                    if (b.has_eq && b.eq_val != con->Text()) return true;
                                    b.has_eq = true;
                                    b.eq_val = con->Text();
                                } else if (op == "<>" || op == "!=") {
                                    b.ne_vals.push_back(con->Text());
                                }
                                if (b.has_eq) {
                                    for (const auto &nv : b.ne_vals)
                                        if (nv == b.eq_val) return true;
                                }
                            }
                            return false;
                        };
                        for (const auto &e : exprs) {
                            if (check_contradiction(check_contradiction, e.get())) return true;
                        }
                        if (sub->type == LogicalOperatorType::LOGICAL_GET)
                            return false;
                        break;
                    }
                    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
                    case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
                    case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
                        const auto *j = static_cast<const LogicalComparisonJoin *>(sub);
                        if (j->children.size() != 2) return false;
                        if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
                            j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE) {
                            return self(self, j->children[0].get());
                        }
                        if (j->join_type == JOIN_RIGHT) {
                            return self(self, j->children[1].get());
                        }
                        if (j->join_type == JOIN_FULL) {
                            return self(self, j->children[0].get()) && self(self, j->children[1].get());
                        }
                        break;
                    }
                    default:
                        break;
                }
                for (const auto &ch : sub->children) {
                    if (self(self, ch.get())) return true;
                }
                return false;
            };
            if (!all_outputs_required && op.children[0]) {
                bool any_win_output_used = false;
                for (size_t i = 0; i < window.window_exprs.size(); ++i) {
                    if (ContainsBinding(required, ColumnBinding{window.table_index, ProjectionIndex{i}})) {
                        any_win_output_used = true;
                        break;
                    }
                }
                if (!any_win_output_used &&
                    !child_needs_window_pullup_barrier(child_needs_window_pullup_barrier, op.children[0].get())) {
                    bool safe_to_drop = !WindowClausesMayThrow(window);
                    for (const auto &we : window.window_exprs) {
                        if (!safe_to_drop) break;
                        if (WindowExprMayThrow(we)) {
                            safe_to_drop = false;
                            break;
                        }
                    }
                    if (safe_to_drop || allow_unsafe_single_prune) {
                        auto kept_child = std::move(op.children[0]);
                        op_ptr = std::move(kept_child);
                        PruneRequiredColumns(op_ptr, required, false, allow_unsafe_single_prune);
                        return;
                    }
                }
            }
            std::set<BindingKey> child_required;
            const std::set<size_t> child_tables = OutputTablesOf(op.children[0].get());
            AddBindingsForTables(required, child_tables, child_required);
            CollectExpressionListBindings(window.partitions, child_required);
            CollectOrderBindings(window.orders, child_required);
            for (const auto &wexpr : window.window_exprs) {
                CollectExpressionListBindings(wexpr.args, child_required);
                CollectExpressionBindings(wexpr.filter_expr.get(), child_required);
            }
            PruneRequiredColumns(op.children[0], child_required, false, allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            if (op.children.empty()) {
                return;
            }
            std::set<BindingKey> child_required = required;
            auto &limit = static_cast<LogicalLimit &>(op);
            CollectExpressionBindings(limit.limit_count.get(), child_required);
            CollectExpressionBindings(limit.limit_offset.get(), child_required);
            PruneRequiredColumns(op.children[0], child_required, all_outputs_required, allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            if (op.children.empty()) {
                return;
            }
            std::set<BindingKey> child_required = required;
            auto &expand = static_cast<LogicalExpandRows &>(op);
            CollectExpressionBindings(expand.repeat_count.get(), child_required);
            PruneRequiredColumns(op.children[0], child_required, false, allow_unsafe_single_prune);
            return;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            for (auto &child : op.children) {
                if (child) {
                    PruneRequiredColumns(child, {}, true, allow_unsafe_single_prune);
                }
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_DELIM_GET:
            return;
        default: {
            for (auto &child : op.children) {
                if (child) {
                    PruneRequiredColumns(child, {}, true, allow_unsafe_single_prune);
                }
            }
            return;
        }
    }
}

void CompactDeadProjectionColumns(LogicalOperator *op,
                                  bool positional_outputs,
                                  const std::set<BindingKey> &all_refs,
                                  std::map<BindingKey, ColumnBinding> &remapped) {
    if (!op) {
        return;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto *proj = static_cast<LogicalProjection *>(op);
            if (!positional_outputs && proj->expressions.size() > 1) {
                const size_t n = proj->expressions.size();
                std::vector<size_t> kept_indices;
                kept_indices.reserve(n);
                for (size_t idx = 0; idx < n; ++idx) {
                    const bool is_ref = all_refs.count({proj->table_index.index, idx}) > 0;
                    const bool must_preserve =
                        proj->preserve_throwing_expressions &&
                        (proj->pinned_expression_indices.count(idx) > 0 ||
                         !core::IsGuaranteedNonThrowingExpr(
                             proj->expressions[idx].get(),
                             /*allow_window_ref=*/true,
                             /*allow_single_table_i16_sum_i64=*/false) ||
                         ProjectionExprRefsThrowingWindow(
                             proj->expressions[idx].get(),
                             proj->children.empty() ? nullptr : proj->children[0].get()));
                    if (is_ref || must_preserve) {
                        kept_indices.push_back(idx);
                    }
                }
                if (kept_indices.empty()) {
                    kept_indices.push_back(0);
                    proj->expressions[0] = std::make_unique<BoundConstantExpression>(
                        core::Value::Null(core::LogicalType::Integer()));
                    if (!proj->output_semantic_keys.empty()) {
                        proj->output_semantic_keys[0].clear();
                    }
                }
                if (kept_indices.size() < n) {
                    const bool sync_names = (proj->output_names.size() == n);
                    const bool sync_keys = (proj->output_semantic_keys.size() == n);
                    std::vector<std::unique_ptr<Expression>> new_exprs;
                    std::vector<std::string> new_names;
                    std::vector<std::string> new_keys;
                    std::set<size_t> new_pinned;
                    new_exprs.reserve(kept_indices.size());
                    if (sync_names) new_names.reserve(kept_indices.size());
                    if (sync_keys) new_keys.reserve(kept_indices.size());

                    for (size_t new_idx = 0; new_idx < kept_indices.size(); ++new_idx) {
                        const size_t old_idx = kept_indices[new_idx];
                        new_exprs.push_back(std::move(proj->expressions[old_idx]));
                        if (sync_names) new_names.push_back(std::move(proj->output_names[old_idx]));
                        if (sync_keys) new_keys.push_back(std::move(proj->output_semantic_keys[old_idx]));
                        if (proj->pinned_expression_indices.count(old_idx) > 0) {
                            new_pinned.insert(new_idx);
                        }
                        if (new_idx != old_idx) {
                            remapped[{proj->table_index.index, old_idx}] =
                                ColumnBinding{proj->table_index, ProjectionIndex{new_idx}};
                        }
                    }
                    proj->expressions = std::move(new_exprs);
                    if (sync_names) proj->output_names = std::move(new_names);
                    if (sync_keys) proj->output_semantic_keys = std::move(new_keys);
                    proj->pinned_expression_indices = std::move(new_pinned);
                }
            }
            for (auto &ch : op->children) {
                CompactDeadProjectionColumns(ch.get(), false, all_refs, remapped);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            for (auto &ch : op->children) {
                CompactDeadProjectionColumns(ch.get(), positional_outputs, all_refs, remapped);
            }
            return;
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            const bool child_pos =
                positional_outputs || static_cast<const LogicalDistinct *>(op)->expressions.empty();
            for (auto &ch : op->children) {
                CompactDeadProjectionColumns(ch.get(), child_pos, all_refs, remapped);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
            for (auto &ch : op->children) {
                CompactDeadProjectionColumns(ch.get(), false, all_refs, remapped);
            }
            return;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto *j = static_cast<const LogicalComparisonJoin *>(op);
            const bool right_hidden =
                (j->join_type == JOIN_SEMI || j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK);
            for (size_t c = 0; c < op->children.size(); ++c) {
                const bool child_pos = (c == 1 && right_hidden) ? false : positional_outputs;
                CompactDeadProjectionColumns(op->children[c].get(), child_pos, all_refs, remapped);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            for (size_t c = 0; c < op->children.size(); ++c) {
                const bool child_pos = (c == 0) ? false : positional_outputs;
                CompactDeadProjectionColumns(op->children[c].get(), child_pos, all_refs, remapped);
            }
            return;
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
            for (size_t c = 0; c < op->children.size(); ++c) {
                const bool child_pos = (c < 2) ? true : positional_outputs;
                CompactDeadProjectionColumns(op->children[c].get(), child_pos, all_refs, remapped);
            }
            return;
        default:
            for (auto &ch : op->children) {
                CompactDeadProjectionColumns(ch.get(), true, all_refs, remapped);
            }
            return;
    }
}

} // namespace

OptimizerPass RemoveUnusedColumns::Pass() const {
    return OptimizerPass::REMOVE_UNUSED_COLUMNS;
}

std::unique_ptr<LogicalOperator> RemoveUnusedColumns::Optimize(std::unique_ptr<LogicalOperator> plan) {
    if (!plan) {
        return nullptr;
    }
    PruneRequiredColumns(plan, {}, true, allow_unsafe_single_prune_);
    std::set<BindingKey> all_refs;
    CollectSubtreeExpressionBindings(plan.get(), all_refs);
    std::map<BindingKey, ColumnBinding> remapped;
    CompactDeadProjectionColumns(plan.get(), /*positional_outputs=*/true, all_refs, remapped);
    if (!remapped.empty()) {
        RemapPlanColumnBindings(plan.get(), remapped);
    }
	return plan;
}

} // namespace yaap
