#include "planner_normalizer.hpp"

#include "decorrelate_dependent_join.hpp"
#include "decorrelate_internal.hpp"
#include "decorrelate_rewrite_utils.hpp"
#include "delim_join_cleanup.hpp"
#include "mark_join_cleanup.hpp"
#include "optimizer/logical/constant_null_folding.hpp"
#include "optimizer/logical/filter_rewrite_utils.hpp"
#include "optimizer/logical/logical_utils.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_core.hpp"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

namespace {

constexpr size_t MAX_PLANNER_NORMALIZATION_ROUNDS = 8;
constexpr size_t MAX_SUBQUERY_CLEANUP_ITERATIONS = 8;

using BindingKey = std::pair<size_t, size_t>;

bool IsParamConst(const BoundConstantExpression* c) {
    return c && !c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0;
}

bool TryExtractConstNonNegInt64(const Expression* expr, int64_t& out) {
    if (!expr || expr->type != ExpressionType::BOUND_CONSTANT) {
        return false;
    }
    const auto* c = static_cast<const BoundConstantExpression*>(expr);
    if (c->IsNull() || IsParamConst(c)) {
        return false;
    }
    if (c->val.HasInt64()) {
        out = c->val.GetInt64();
        return out >= 0;
    }
    const std::string& s = c->Text();
    if (s.empty()) {
        return false;
    }
    for (unsigned char ch : s) {
        if (!std::isdigit(ch)) {
            return false;
        }
    }
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || (end != nullptr && *end != '\0') || parsed < 0) {
        return false;
    }
    out = static_cast<int64_t>(parsed);
    return true;
}

bool IsZeroOrNullOffsetExpr(const Expression* expr) {
    if (!expr) {
        return true;
    }
    if (expr->type != ExpressionType::BOUND_CONSTANT) {
        return false;
    }
    const auto* c = static_cast<const BoundConstantExpression*>(expr);
    if (IsParamConst(c)) {
        return false;
    }
    if (c->IsNull()) {
        return true;
    }
    int64_t v = -1;
    return TryExtractConstNonNegInt64(expr, v) && v == 0;
}

bool IsConstFalseOrNullFilterExpr(const Expression* expr) {
    if (!expr || expr->type != ExpressionType::BOUND_CONSTANT) {
        return false;
    }
    const auto* c = static_cast<const BoundConstantExpression*>(expr);
    if (IsParamConst(c)) {
        return false;
    }
    if (c->IsNull()) {
        return true;
    }
    if (c->return_type.id == core::LogicalTypeId::BOOLEAN) {
        if (c->val.HasInt64()) {
            return c->val.GetInt64() == 0;
        }
        const std::string& t = c->Text();
        return t == "false" || t == "FALSE" || t == "f" || t == "0";
    }
    return false;
}

bool IsNonThrowingExpr(const Expression* e) noexcept {
    return core::IsGuaranteedNonThrowingExpr(
        e, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
}

bool IsProvablyAtMostOneRow(const LogicalOperator* op) {
    const LogicalOperator* cur = op;
    while (cur && (cur->type == LogicalOperatorType::LOGICAL_PROJECTION ||
                   cur->type == LogicalOperatorType::LOGICAL_FILTER ||
                   cur->type == LogicalOperatorType::LOGICAL_ORDER)) {
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    if (!cur) {
        return false;
    }
    if (cur->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return static_cast<const LogicalAggregate*>(cur)->groups.empty();
    }
    if (cur->type == LogicalOperatorType::LOGICAL_LIMIT) {
        const auto* lim = static_cast<const LogicalLimit*>(cur);
        if (lim->limit_with_ties) {
            return false;
        }
        int64_t lv = -1;
        return TryExtractConstNonNegInt64(lim->limit_count.get(), lv) && lv <= 1;
    }
    if (cur->type == LogicalOperatorType::LOGICAL_DUMMY) {
        return true;
    }
    if (cur->type == LogicalOperatorType::LOGICAL_VALUES) {
        return static_cast<const LogicalValues*>(cur)->rows.size() <= 1;
    }
    return false;
}

bool SubtreeIsNonThrowingForEmptyPrune(const LogicalOperator* op) {
    if (!op) {
        return true;
    }
    auto all_safe = [](const std::vector<std::unique_ptr<Expression>>& exprs) {
        for (const auto& e : exprs) {
            if (!IsNonThrowingExpr(e.get())) {
                return false;
            }
        }
        return true;
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            if (!all_safe(static_cast<const LogicalGet*>(op)->filters)) return false;
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            if (!all_safe(static_cast<const LogicalFilter*>(op)->expressions)) return false;
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            if (!all_safe(static_cast<const LogicalProjection*>(op)->expressions)) return false;
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            if (!all_safe(agg->groups) || !all_safe(agg->expressions)) return false;
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER:
            for (const auto& o : static_cast<const LogicalOrder*>(op)->orders) {
                if (!IsNonThrowingExpr(o.expression.get())) return false;
            }
            break;
        case LogicalOperatorType::LOGICAL_DISTINCT:
            if (!all_safe(static_cast<const LogicalDistinct*>(op)->expressions)) return false;
            break;
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            int64_t dummy = 0;
            if ((lim->limit_count &&
                 !(lim->limit_count->type == ExpressionType::BOUND_CONSTANT &&
                   (static_cast<const BoundConstantExpression*>(lim->limit_count.get())->IsNull() ||
                    TryExtractConstNonNegInt64(lim->limit_count.get(), dummy)))) ||
                (lim->limit_offset &&
                 !(lim->limit_offset->type == ExpressionType::BOUND_CONSTANT &&
                   (static_cast<const BoundConstantExpression*>(lim->limit_offset.get())->IsNull() ||
                    TryExtractConstNonNegInt64(lim->limit_offset.get(), dummy))))) {
                return false;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (!all_safe(j->conditions)) return false;
            if (j->join_type == JOIN_SINGLE &&
                (op->children.size() != 2 || !IsProvablyAtMostOneRow(op->children[1].get()))) {
                return false;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_VALUES: {
            for (const auto& row : static_cast<const LogicalValues*>(op)->rows) {
                if (!all_safe(row)) return false;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DUMMY:
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        case LogicalOperatorType::LOGICAL_DELIM_GET:
        case LogicalOperatorType::LOGICAL_CTE_REF:
            break;
        default:
            return false;
    }
    for (const auto& ch : op->children) {
        if (!SubtreeIsNonThrowingForEmptyPrune(ch.get())) {
            return false;
        }
    }
    return true;
}

bool SubtreeIsStaticallyEmptyPreDecorrelate(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* f = static_cast<const LogicalFilter*>(op);
            for (const auto& e : f->expressions) {
                if (IsConstFalseOrNullFilterExpr(e.get())) {
                    return true;
                }
            }
            return !f->children.empty() && SubtreeIsStaticallyEmptyPreDecorrelate(f->children[0].get());
        }
        case LogicalOperatorType::LOGICAL_GET: {
            const auto* g = static_cast<const LogicalGet*>(op);
            for (const auto& e : g->filters) {
                if (IsConstFalseOrNullFilterExpr(e.get())) {
                    return true;
                }
            }
            return false;
        }
        case LogicalOperatorType::LOGICAL_VALUES:
            return static_cast<const LogicalValues*>(op)->rows.empty();
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            int64_t cnt = -1;
            if (!lim->limit_with_ties && TryExtractConstNonNegInt64(lim->limit_count.get(), cnt) && cnt == 0) {
                return true;
            }
            return !lim->children.empty() && SubtreeIsStaticallyEmptyPreDecorrelate(lim->children[0].get());
        }
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return !op->children.empty() && SubtreeIsStaticallyEmptyPreDecorrelate(op->children[0].get());
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return op->children.size() == 2 &&
                   (SubtreeIsStaticallyEmptyPreDecorrelate(op->children[0].get()) ||
                    SubtreeIsStaticallyEmptyPreDecorrelate(op->children[1].get()));
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->children.size() != 2) return false;
            const bool le = SubtreeIsStaticallyEmptyPreDecorrelate(j->children[0].get());
            const bool re = SubtreeIsStaticallyEmptyPreDecorrelate(j->children[1].get());
            if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) return le || re;
            if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
                j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE) return le;
            if (j->join_type == JOIN_RIGHT) return re;
            if (j->join_type == JOIN_FULL) return le && re;
            return false;
        }
        default:
            return false;
    }
}

void CollectExprBindings(const Expression* e, std::set<BindingKey>& out) {
    if (!e) return;
    switch (e->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* cr = static_cast<const BoundColumnRefExpression*>(e);
            out.insert({cr->binding.table_index.index, cr->binding.column_index.index});
            return;
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(e);
            for (const auto& ch : fn->children) CollectExprBindings(ch.get(), out);
            CollectExprBindings(fn->filter_expr.get(), out);
            return;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            const auto* agg = static_cast<const BoundAggregateExpression*>(e);
            for (const auto& ch : agg->children) CollectExprBindings(ch.get(), out);
            CollectExprBindings(agg->filter_expr.get(), out);
            for (const auto& ok : agg->order_by) CollectExprBindings(ok.expr.get(), out);
            for (const auto& da : agg->direct_args) CollectExprBindings(da.get(), out);
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION:
            for (const auto& ch : static_cast<const BoundConjunctionExpression*>(e)->children) {
                CollectExprBindings(ch.get(), out);
            }
            return;
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(e);
            for (const auto& chk : c->case_checks) {
                CollectExprBindings(chk.when_expr.get(), out);
                CollectExprBindings(chk.then_expr.get(), out);
            }
            CollectExprBindings(c->else_expr.get(), out);
            return;
        }
        case ExpressionType::BOUND_CAST:
            CollectExprBindings(static_cast<const BoundCastExpression*>(e)->child.get(), out);
            return;
        default:
            return;
    }
}

bool SubtreeReferencesAnyTableSet(const LogicalOperator* op, const std::set<size_t>& tables) {
    if (!op || tables.empty()) return false;
    auto list_refs = [&](const std::vector<std::unique_ptr<Expression>>& exprs) {
        for (const auto& e : exprs) {
            if (ExpressionReferencesAnyAllowedTable(e.get(), tables)) return true;
        }
        return false;
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            if (list_refs(static_cast<const LogicalGet*>(op)->filters)) return true;
            break;
        case LogicalOperatorType::LOGICAL_VALUES:
            for (const auto& r : static_cast<const LogicalValues*>(op)->rows) {
                if (list_refs(r)) return true;
            }
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            if (list_refs(static_cast<const LogicalFilter*>(op)->expressions)) return true;
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            if (list_refs(static_cast<const LogicalProjection*>(op)->expressions)) return true;
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            if (list_refs(agg->groups) || list_refs(agg->expressions)) return true;
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
            if (list_refs(static_cast<const LogicalComparisonJoin*>(op)->conditions)) return true;
            break;
        case LogicalOperatorType::LOGICAL_ORDER:
            for (const auto& o : static_cast<const LogicalOrder*>(op)->orders) {
                if (ExpressionReferencesAnyAllowedTable(o.expression.get(), tables)) return true;
            }
            break;
        case LogicalOperatorType::LOGICAL_DISTINCT:
            if (list_refs(static_cast<const LogicalDistinct*>(op)->expressions)) return true;
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto* win = static_cast<const LogicalWindow*>(op);
            if (list_refs(win->partitions)) return true;
            for (const auto& o : win->orders) {
                if (ExpressionReferencesAnyAllowedTable(o.expression.get(), tables)) return true;
            }
            for (const auto& w : win->window_exprs) {
                if (list_refs(w.args) || ExpressionReferencesAnyAllowedTable(w.filter_expr.get(), tables)) return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            if (ExpressionReferencesAnyAllowedTable(lim->limit_count.get(), tables) ||
                ExpressionReferencesAnyAllowedTable(lim->limit_offset.get(), tables)) return true;
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            if (ExpressionReferencesAnyAllowedTable(
                    static_cast<const LogicalExpandRows*>(op)->repeat_count.get(), tables)) return true;
            break;
        case LogicalOperatorType::LOGICAL_DELIM_GET:
            for (const auto& b : static_cast<const LogicalDelimGet*>(op)->outer_bindings) {
                if (tables.count(b.table_index.index) > 0) return true;
            }
            break;
        default:
            break;
    }
    for (const auto& ch : op->children) {
        if (SubtreeReferencesAnyTableSet(ch.get(), tables)) return true;
    }
    return false;
}

bool SubtreeIsPullUpEmptyNorm(const LogicalOperator* op) {
    if (!op) return false;
    auto is_static_false_const = [](const Expression* e) -> bool {
        if (!e || e->type != ExpressionType::BOUND_CONSTANT) return false;
        const auto* c = static_cast<const BoundConstantExpression*>(e);
        if (!c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0) {
            return false;
        }
        if (c->IsNull()) return true;
        if (c->return_type.id == core::LogicalTypeId::BOOLEAN) {
            if (c->val.HasInt64()) return c->val.GetInt64() == 0;
            const std::string& t = c->Text();
            return t == "false" || t == "FALSE" || t == "f" || t == "0";
        }
        return false;
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_DISTINCT:
            return false;
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* f = static_cast<const LogicalFilter*>(op);
            for (const auto& e : f->expressions) {
                if (is_static_false_const(e.get())) return true;
            }
            return !f->children.empty() && SubtreeIsPullUpEmptyNorm(f->children[0].get());
        }
        case LogicalOperatorType::LOGICAL_GET: {
            const auto* g = static_cast<const LogicalGet*>(op);
            for (const auto& e : g->filters) {
                if (is_static_false_const(e.get())) return true;
            }
            return false;
        }
        case LogicalOperatorType::LOGICAL_VALUES:
            return static_cast<const LogicalValues*>(op)->rows.empty();
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_ORDER:
            return !op->children.empty() && SubtreeIsPullUpEmptyNorm(op->children[0].get());
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return op->children.size() == 2 &&
                   (SubtreeIsPullUpEmptyNorm(op->children[0].get()) ||
                    SubtreeIsPullUpEmptyNorm(op->children[1].get()));
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->children.size() != 2) return false;
            if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) {
                for (const auto& c : j->conditions) {
                    if (is_static_false_const(c.get())) return true;
                }
                return SubtreeIsPullUpEmptyNorm(j->children[0].get()) ||
                       SubtreeIsPullUpEmptyNorm(j->children[1].get());
            }
            if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
                j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE) {
                return SubtreeIsPullUpEmptyNorm(j->children[0].get());
            }
            if (j->join_type == JOIN_RIGHT) {
                return SubtreeIsPullUpEmptyNorm(j->children[1].get());
            }
            return false;
        }
        default:
            return false;
    }
}

void HoistOuterOnlyFiltersFromSpine(LogicalOperator* op,
                                    const std::set<size_t>& exposed_left_tables,
                                    std::vector<std::unique_ptr<Expression>>& hoisted,
                                    bool allow_top_throwing = false,
                                    bool saw_throwing_above = false) {
    if (!op || exposed_left_tables.empty()) {
        return;
    }
    if (allow_top_throwing && SubtreeIsPullUpEmptyNorm(op)) {
        allow_top_throwing = false;
    }
    auto extract_from_list = [&](std::vector<std::unique_ptr<Expression>>& exprs,
                                 bool allow_throwing_here) {
        SplitConjunctionList(exprs);
        std::vector<std::unique_ptr<Expression>> kept;
        kept.reserve(exprs.size());
        for (auto& e : exprs) {
            if (e &&
                ExpressionReferencesAnyAllowedTable(e.get(), exposed_left_tables) &&
                ExpressionReferencesOnlyAllowedTables(e.get(), exposed_left_tables) &&
                (allow_throwing_here || IsNonThrowingExpr(e.get()))) {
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
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto& exprs = static_cast<LogicalFilter*>(op)->expressions;
            std::vector<std::unique_ptr<Expression>> local_hoisted;
            SplitConjunctionList(exprs);
            std::vector<std::unique_ptr<Expression>> kept;
            kept.reserve(exprs.size());
            for (auto& e : exprs) {
                if (e &&
                    ExpressionReferencesAnyAllowedTable(e.get(), exposed_left_tables) &&
                    ExpressionReferencesOnlyAllowedTables(e.get(), exposed_left_tables) &&
                    (allow_top_throwing || IsNonThrowingExpr(e.get()))) {
                    local_hoisted.push_back(std::move(e));
                } else {
                    kept.push_back(std::move(e));
                }
            }
            if (kept.empty()) {
                kept.push_back(std::make_unique<BoundConstantExpression>(core::Value::Boolean(true)));
            }
            exprs = std::move(kept);

            bool local_has_throwing = false;
            for (const auto& lh : local_hoisted) {
                if (lh && !IsNonThrowingExpr(lh.get())) {
                    local_has_throwing = true;
                    break;
                }
            }
            bool has_remaining_filter = false;
            bool has_remaining_throwing = false;
            for (const auto& rem : exprs) {
                if (!rem || rem->type != ExpressionType::BOUND_CONSTANT) {
                    has_remaining_filter = true;
                }
                if (rem && !IsNonThrowingExpr(rem.get())) {
                    has_remaining_throwing = true;
                }
            }
            if (!has_remaining_throwing && op->children.size() == 1) {
                HoistOuterOnlyFiltersFromSpine(
                    op->children[0].get(),
                    exposed_left_tables,
                    hoisted,
                    allow_top_throwing && !has_remaining_filter,
                    saw_throwing_above || local_has_throwing);
            }
            for (auto& lh : local_hoisted) {
                hoisted.push_back(std::move(lh));
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_GET:
            extract_from_list(static_cast<LogicalGet*>(op)->filters, false);
            return;
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
            if (op->children.size() == 1) {
                HoistOuterOnlyFiltersFromSpine(
                    op->children[0].get(), exposed_left_tables, hoisted,
                    allow_top_throwing, saw_throwing_above);
            }
            return;
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            /* Do not hoist inner filters across a LIMIT pull-up barrier when a
             * potentially-throwing filter already sits above this LIMIT (on the
             * outer child or hoisted from an enclosing SubPlan One-Time Filter),
             * otherwise OrderFilterConjunctsInPlan can reorder the inner filter
             * ahead of the outer throwing expression. */
            if (!saw_throwing_above && !lim->limit_with_ties && op->children.size() == 1) {
                const bool is_limit_all =
                    !lim->limit_count ||
                    (lim->limit_count->type == ExpressionType::BOUND_CONSTANT &&
                     static_cast<const BoundConstantExpression*>(lim->limit_count.get())->IsNull() &&
                     !IsParamConst(static_cast<const BoundConstantExpression*>(lim->limit_count.get())));
                int64_t cnt = -1;
                const bool is_pos_limit =
                    is_limit_all ||
                    (TryExtractConstNonNegInt64(lim->limit_count.get(), cnt) && cnt >= 1);
                const bool keep_top_throwing =
                    allow_top_throwing &&
                    IsZeroOrNullOffsetExpr(lim->limit_offset.get()) &&
                    is_pos_limit &&
                    !SubtreeIsPullUpEmptyNorm(op->children[0].get());
                HoistOuterOnlyFiltersFromSpine(
                    op->children[0].get(), exposed_left_tables, hoisted,
                    keep_top_throwing, saw_throwing_above);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            if (op->children.size() == 2) {
                HoistOuterOnlyFiltersFromSpine(
                    op->children[0].get(), exposed_left_tables, hoisted, false, saw_throwing_above);
                HoistOuterOnlyFiltersFromSpine(
                    op->children[1].get(), exposed_left_tables, hoisted, false, saw_throwing_above);
            }
            return;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            if (j->join_type == JOIN_INNER && !j->null_aware_mark && op->children.size() == 2) {
                extract_from_list(j->conditions, false);
                bool cond_may_throw = false;
                for (const auto& c : j->conditions) {
                    if (c && !IsNonThrowingExpr(c.get())) {
                        cond_may_throw = true;
                        break;
                    }
                }
                if (!cond_may_throw) {
                    HoistOuterOnlyFiltersFromSpine(
                        op->children[0].get(), exposed_left_tables, hoisted, false, saw_throwing_above);
                    HoistOuterOnlyFiltersFromSpine(
                        op->children[1].get(), exposed_left_tables, hoisted, false, saw_throwing_above);
                }
            } else if ((j->join_type == JOIN_LEFT || j->join_type == JOIN_SEMI ||
                        j->join_type == JOIN_ANTI || j->join_type == JOIN_SINGLE ||
                        j->join_type == JOIN_MARK) &&
                       op->children.size() == 2) {
                bool cond_may_throw = false;
                for (const auto& c : j->conditions) {
                    if (c && !IsNonThrowingExpr(c.get())) {
                        cond_may_throw = true;
                        break;
                    }
                }
                const bool single_rhs_safe =
                    j->join_type != JOIN_SINGLE ||
                    (!j->dependent &&
                     IsProvablyAtMostOneRow(op->children[1].get()) &&
                     SubtreeIsNonThrowingForEmptyPrune(op->children[1].get()));
                if (!cond_may_throw && single_rhs_safe) {
                    const bool pass_top =
                        allow_top_throwing &&
                        j->join_type == JOIN_SINGLE &&
                        j->conditions.empty();
                    HoistOuterOnlyFiltersFromSpine(
                        op->children[0].get(), exposed_left_tables, hoisted,
                        pass_top, saw_throwing_above);
                }
            }
            return;
        }
        default:
            return;
    }
}

bool SubtreeNonProjectionReferencesAnyTable(const LogicalOperator* op,
                                            const std::set<size_t>& target_tables) {
    if (!op || target_tables.empty()) return false;
    auto check_list = [&](const std::vector<std::unique_ptr<Expression>>& exprs) {
        for (const auto& e : exprs) {
            if (ExpressionReferencesAnyAllowedTable(e.get(), target_tables)) return true;
        }
        return false;
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            if (check_list(static_cast<const LogicalGet*>(op)->filters)) return true;
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            if (check_list(static_cast<const LogicalFilter*>(op)->expressions)) return true;
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            if (check_list(agg->groups) || check_list(agg->expressions)) return true;
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
            if (check_list(static_cast<const LogicalComparisonJoin*>(op)->conditions)) return true;
            break;
        case LogicalOperatorType::LOGICAL_ORDER:
            for (const auto& o : static_cast<const LogicalOrder*>(op)->orders) {
                if (ExpressionReferencesAnyAllowedTable(o.expression.get(), target_tables)) return true;
            }
            break;
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            if (ExpressionReferencesAnyAllowedTable(lim->limit_count.get(), target_tables) ||
                ExpressionReferencesAnyAllowedTable(lim->limit_offset.get(), target_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT:
            if (check_list(static_cast<const LogicalDistinct*>(op)->expressions)) return true;
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto* win = static_cast<const LogicalWindow*>(op);
            if (check_list(win->partitions)) return true;
            for (const auto& o : win->orders) {
                if (ExpressionReferencesAnyAllowedTable(o.expression.get(), target_tables)) return true;
            }
            for (const auto& we : win->window_exprs) {
                if (check_list(we.args) ||
                    ExpressionReferencesAnyAllowedTable(we.filter_expr.get(), target_tables)) {
                    return true;
                }
            }
            break;
        }
        default:
            break;
    }
    for (const auto& ch : op->children) {
        if (SubtreeNonProjectionReferencesAnyTable(ch.get(), target_tables)) return true;
    }
    return false;
}

bool SubtreeAnyExpressionReferencesTables(const LogicalOperator* op,
                                          const std::set<size_t>& target_tables) {
    if (!op || target_tables.empty()) return false;
    if (op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        for (const auto& e : static_cast<const LogicalProjection*>(op)->expressions) {
            if (ExpressionReferencesAnyAllowedTable(e.get(), target_tables)) return true;
        }
    }
    return SubtreeNonProjectionReferencesAnyTable(op, target_tables);
}

bool AllSingleTableRefsHoistableFromSpine(const LogicalOperator* op,
                                          const std::set<size_t>& single_tables,
                                          const std::set<size_t>& outer_tables,
                                          bool allow_projections,
                                          bool allow_top_throwing = true) {
    if (!op || single_tables.empty()) return true;
    if (!SubtreeAnyExpressionReferencesTables(op, single_tables)) return true;
    if (SubtreeIsPullUpEmptyNorm(op)) return false;

    std::set<size_t> allowed = outer_tables;
    allowed.insert(single_tables.begin(), single_tables.end());

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            if (!allow_projections) {
                for (const auto& e : static_cast<const LogicalProjection*>(op)->expressions) {
                    if (ExpressionReferencesAnyAllowedTable(e.get(), single_tables)) return false;
                }
            }
            return op->children.size() == 1 &&
                   AllSingleTableRefsHoistableFromSpine(
                       op->children[0].get(), single_tables, outer_tables,
                       allow_projections, allow_top_throwing);
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            for (const auto& o : static_cast<const LogicalOrder*>(op)->orders) {
                if (ExpressionReferencesAnyAllowedTable(o.expression.get(), single_tables)) return false;
            }
            return op->children.size() == 1 &&
                   AllSingleTableRefsHoistableFromSpine(
                       op->children[0].get(), single_tables, outer_tables,
                       allow_projections, allow_top_throwing);
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            for (const auto& e : static_cast<const LogicalDistinct*>(op)->expressions) {
                if (ExpressionReferencesAnyAllowedTable(e.get(), single_tables)) return false;
            }
            return op->children.size() == 1 &&
                   AllSingleTableRefsHoistableFromSpine(
                       op->children[0].get(), single_tables, outer_tables,
                       allow_projections, allow_top_throwing);
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            if (lim->limit_with_ties || op->children.size() != 1 ||
                ExpressionReferencesAnyAllowedTable(lim->limit_count.get(), single_tables) ||
                ExpressionReferencesAnyAllowedTable(lim->limit_offset.get(), single_tables)) {
                return false;
            }
            const bool is_limit_all =
                !lim->limit_count ||
                (lim->limit_count->type == ExpressionType::BOUND_CONSTANT &&
                 static_cast<const BoundConstantExpression*>(lim->limit_count.get())->IsNull() &&
                 !IsParamConst(static_cast<const BoundConstantExpression*>(lim->limit_count.get())));
            int64_t cnt = -1;
            const bool is_pos_limit =
                is_limit_all ||
                (TryExtractConstNonNegInt64(lim->limit_count.get(), cnt) && cnt >= 1);
            const bool keep_top_throwing =
                allow_top_throwing &&
                IsZeroOrNullOffsetExpr(lim->limit_offset.get()) &&
                is_pos_limit &&
                !SubtreeIsPullUpEmptyNorm(op->children[0].get());
            return AllSingleTableRefsHoistableFromSpine(
                op->children[0].get(), single_tables, outer_tables,
                allow_projections, keep_top_throwing);
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* flt = static_cast<const LogicalFilter*>(op);
            bool has_rem_filter = false;
            bool has_rem_throwing = false;
            auto check_conj = [&](auto&& self, Expression* e) -> bool {
                if (!e) return true;
                if (e->type == ExpressionType::BOUND_CONJUNCTION &&
                    static_cast<const BoundConjunctionExpression*>(e)->conjunction_kind == ConjunctionKind::AND) {
                    for (const auto& ch : static_cast<const BoundConjunctionExpression*>(e)->children) {
                        if (!self(self, ch.get())) return false;
                    }
                    return true;
                }
                const bool touches_single = ExpressionReferencesAnyAllowedTable(e, single_tables);
                const bool can_hoist =
                    ExpressionReferencesAnyAllowedTable(e, allowed) &&
                    ExpressionReferencesOnlyAllowedTables(e, allowed) &&
                    (allow_top_throwing || IsNonThrowingExpr(e));
                if (touches_single && !can_hoist) return false;
                if (!can_hoist) {
                    if (e->type != ExpressionType::BOUND_CONSTANT) has_rem_filter = true;
                    if (!IsNonThrowingExpr(e)) has_rem_throwing = true;
                }
                return true;
            };
            for (const auto& e : flt->expressions) {
                if (!check_conj(check_conj, e.get())) return false;
            }
            if (op->children.size() != 1) return false;
            if (has_rem_throwing) {
                return !SubtreeAnyExpressionReferencesTables(op->children[0].get(), single_tables);
            }
            return AllSingleTableRefsHoistableFromSpine(
                op->children[0].get(), single_tables, outer_tables,
                allow_projections, allow_top_throwing && !has_rem_filter);
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (op->children.size() != 2) return false;
            for (const auto& c : j->conditions) {
                if (ExpressionReferencesAnyAllowedTable(c.get(), single_tables)) return false;
            }
            if (j->join_type == JOIN_SINGLE &&
                !j->dependent &&
                j->conditions.empty() &&
                IsProvablyAtMostOneRow(op->children[1].get()) &&
                SubtreeIsNonThrowingForEmptyPrune(op->children[1].get()) &&
                !SubtreeAnyExpressionReferencesTables(op->children[1].get(), single_tables)) {
                return AllSingleTableRefsHoistableFromSpine(
                    op->children[0].get(), single_tables, outer_tables,
                    allow_projections, allow_top_throwing);
            }
            return false;
        }
        default:
            return false;
    }
}

void HoistUncorrelatedSingleJoinsFromSpine(std::unique_ptr<LogicalOperator>& node,
                                           const LogicalOperator* spine_root,
                                           const std::set<size_t>& outer_tables,
                                           bool allow_projections,
                                           std::vector<std::unique_ptr<LogicalOperator>>& hoisted_singles) {
    if (!node) return;
    switch (node->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
            if (node->children.size() == 1) {
                HoistUncorrelatedSingleJoinsFromSpine(
                    node->children[0], spine_root, outer_tables, allow_projections, hoisted_singles);
            }
            return;
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(node.get());
            if (!lim->limit_with_ties && node->children.size() == 1) {
                HoistUncorrelatedSingleJoinsFromSpine(
                    node->children[0], spine_root, outer_tables, allow_projections, hoisted_singles);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(node.get());
            if (node->children.size() != 2 || !node->children[0] || !node->children[1]) {
                return;
            }
            if (j->join_type == JOIN_SINGLE && !j->dependent && !j->has_mark_index && j->conditions.empty()) {
                HoistUncorrelatedSingleJoinsFromSpine(
                    node->children[0], spine_root, outer_tables, allow_projections, hoisted_singles);
                std::set<size_t> forbidden = outer_tables;
                decorrelate_detail::CollectExposedOutputTables(node->children[0].get(), forbidden);
                std::set<size_t> single_tables;
                decorrelate_detail::CollectExposedOutputTables(node->children[1].get(), single_tables);
                const bool refs_ok =
                    (allow_projections && !SubtreeNonProjectionReferencesAnyTable(spine_root, single_tables)) ||
                    AllSingleTableRefsHoistableFromSpine(
                        spine_root, single_tables, outer_tables, allow_projections, /*allow_top_throwing=*/true);
                if (!SubtreeReferencesAnyTableSet(node->children[1].get(), forbidden) &&
                    refs_ok &&
                    IsProvablyAtMostOneRow(node->children[1].get()) &&
                    SubtreeIsNonThrowingForEmptyPrune(node->children[1].get())) {
                    auto left_child = std::move(node->children[0]);
                    auto single_shell = std::move(node);
                    node = std::move(left_child);
                    hoisted_singles.push_back(std::move(single_shell));
                }
                return;
            }
            if (j->join_type == JOIN_INNER && !j->dependent && !j->null_aware_mark) {
                HoistUncorrelatedSingleJoinsFromSpine(
                    node->children[0], spine_root, outer_tables, allow_projections, hoisted_singles);
                HoistUncorrelatedSingleJoinsFromSpine(
                    node->children[1], spine_root, outer_tables, allow_projections, hoisted_singles);
            }
            return;
        }
        default:
            return;
    }
}

void CollectSubtreeBindingsNorm(const LogicalOperator* op, std::set<BindingKey>& out) {
    if (!op) return;
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            for (const auto& e : static_cast<const LogicalGet*>(op)->filters) CollectExprBindings(e.get(), out);
            break;
        case LogicalOperatorType::LOGICAL_VALUES:
            for (const auto& r : static_cast<const LogicalValues*>(op)->rows) {
                for (const auto& e : r) CollectExprBindings(e.get(), out);
            }
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            for (const auto& e : static_cast<const LogicalFilter*>(op)->expressions) CollectExprBindings(e.get(), out);
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            for (const auto& e : static_cast<const LogicalProjection*>(op)->expressions) CollectExprBindings(e.get(), out);
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            for (const auto& e : agg->groups) CollectExprBindings(e.get(), out);
            for (const auto& e : agg->expressions) CollectExprBindings(e.get(), out);
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            for (const auto& e : j->conditions) CollectExprBindings(e.get(), out);
            if (op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
                for (const auto& cb : static_cast<const LogicalDependentJoin*>(op)->correlated_columns) {
                    out.insert({cb.table_index.index, cb.column_index.index});
                }
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER:
            for (const auto& o : static_cast<const LogicalOrder*>(op)->orders) CollectExprBindings(o.expression.get(), out);
            break;
        case LogicalOperatorType::LOGICAL_DISTINCT:
            for (const auto& e : static_cast<const LogicalDistinct*>(op)->expressions) CollectExprBindings(e.get(), out);
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto* win = static_cast<const LogicalWindow*>(op);
            for (const auto& e : win->partitions) CollectExprBindings(e.get(), out);
            for (const auto& o : win->orders) CollectExprBindings(o.expression.get(), out);
            for (const auto& w : win->window_exprs) {
                for (const auto& a : w.args) CollectExprBindings(a.get(), out);
                CollectExprBindings(w.filter_expr.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            CollectExprBindings(lim->limit_count.get(), out);
            CollectExprBindings(lim->limit_offset.get(), out);
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            CollectExprBindings(static_cast<const LogicalExpandRows*>(op)->repeat_count.get(), out);
            break;
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            const auto* dg = static_cast<const LogicalDelimGet*>(op);
            for (const auto& cb : dg->outer_bindings) {
                out.insert({cb.table_index.index, cb.column_index.index});
            }
            for (const auto& cb : dg->correlated_columns) {
                out.insert({cb.table_index.index, cb.column_index.index});
            }
            break;
        }
        default:
            break;
    }
    for (const auto& ch : op->children) {
        CollectSubtreeBindingsNorm(ch.get(), out);
    }
}

void CollectExprReferencedTablesNorm(const Expression* e, std::set<size_t>& tables) {
    if (!e) return;
    CollectReferencedTables(const_cast<Expression*>(e), tables);
}

void CollectSubtreeReferencedTablesNorm(const LogicalOperator* op, std::set<size_t>& tables) {
    if (!op) return;
    std::set<BindingKey> bindings;
    CollectSubtreeBindingsNorm(op, bindings);
    for (const auto& bk : bindings) {
        tables.insert(bk.first);
    }
}

void StripSemiAntiMarkRedundantDistinct(std::unique_ptr<LogicalOperator>& right_child,
                                        const std::vector<std::unique_ptr<Expression>>& join_conditions,
                                        bool& changed) {
    std::set<BindingKey> required_bindings;
    for (const auto& cond : join_conditions) {
        CollectExprBindings(cond.get(), required_bindings);
    }
    std::unique_ptr<LogicalOperator>* slot = &right_child;
    while (*slot && (*slot)->children.size() == 1 && (*slot)->children[0]) {
        if ((*slot)->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            const auto* proj = static_cast<const LogicalProjection*>(slot->get());
            for (const auto& e : proj->expressions) {
                if (!IsNonThrowingExpr(e.get())) return;
            }
            std::set<BindingKey> next_required;
            for (const auto& bk : required_bindings) {
                if (bk.first == proj->table_index.index) {
                    if (bk.second < proj->expressions.size()) {
                        CollectExprBindings(proj->expressions[bk.second].get(), next_required);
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
            const auto* flt = static_cast<const LogicalFilter*>(slot->get());
            for (const auto& e : flt->expressions) {
                if (!IsNonThrowingExpr(e.get())) return;
                CollectExprBindings(e.get(), required_bindings);
            }
            slot = &(*slot)->children[0];
            continue;
        }
        if ((*slot)->type == LogicalOperatorType::LOGICAL_ORDER) {
            const auto* ord = static_cast<const LogicalOrder*>(slot->get());
            for (const auto& o : ord->orders) {
                if (!IsNonThrowingExpr(o.expression.get())) return;
            }
            slot = &(*slot)->children[0];
            continue;
        }
        if ((*slot)->type == LogicalOperatorType::LOGICAL_DISTINCT) {
            auto* dist = static_cast<LogicalDistinct*>(slot->get());
            std::set<BindingKey> distinct_col_keys;
            for (const auto& e : dist->expressions) {
                if (!IsNonThrowingExpr(e.get())) return;
                if (e && e->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* cr = static_cast<const BoundColumnRefExpression*>(e.get());
                    distinct_col_keys.insert({cr->binding.table_index.index, cr->binding.column_index.index});
                }
            }
            if (!dist->expressions.empty() && !required_bindings.empty()) {
                std::set<size_t> child_tables;
                decorrelate_detail::CollectExposedOutputTables(dist->children[0].get(), child_tables);
                for (const auto& req : required_bindings) {
                    if (child_tables.count(req.first) > 0 && distinct_col_keys.count(req) == 0) {
                        /* DISTINCT ON (k) where a non-key column is referenced above: preserve DISTINCT. */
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

bool SubtreeHasDelimGetNorm(const LogicalOperator* op) {
    if (!op) return false;
    if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET) return true;
    for (const auto& ch : op->children) {
        if (SubtreeHasDelimGetNorm(ch.get())) return true;
    }
    return false;
}

void BoundUnusedDuplicateInsensitiveBranches(std::unique_ptr<LogicalOperator>& node,
                                             const std::set<size_t>& required_tables_above,
                                             const std::set<size_t>& correlated_outer_tables,
                                             bool& changed) {
    if (!node) return;
    switch (node->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            if (node->children.size() != 1 || !node->children[0]) return;
            auto* proj = static_cast<LogicalProjection*>(node.get());
            std::set<size_t> child_req;
            for (size_t t : required_tables_above) {
                if (t != proj->table_index.index) {
                    child_req.insert(t);
                }
            }
            if (required_tables_above.count(proj->table_index.index) > 0) {
                for (const auto& e : proj->expressions) {
                    CollectExprReferencedTablesNorm(e.get(), child_req);
                }
            }
            BoundUnusedDuplicateInsensitiveBranches(
                node->children[0], child_req, correlated_outer_tables, changed);
            return;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            if (node->children.size() != 1 || !node->children[0]) return;
            std::set<size_t> child_req = required_tables_above;
            for (const auto& e : static_cast<LogicalFilter*>(node.get())->expressions) {
                CollectExprReferencedTablesNorm(e.get(), child_req);
            }
            BoundUnusedDuplicateInsensitiveBranches(
                node->children[0], child_req, correlated_outer_tables, changed);
            return;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            if (node->children.size() != 1 || !node->children[0]) return;
            std::set<size_t> child_req = required_tables_above;
            const auto* dist = static_cast<const LogicalDistinct*>(node.get());
            if (dist->expressions.empty()) {
                decorrelate_detail::CollectExposedOutputTables(node->children[0].get(), child_req);
            } else {
                for (const auto& e : dist->expressions) {
                    CollectExprReferencedTablesNorm(e.get(), child_req);
                }
            }
            BoundUnusedDuplicateInsensitiveBranches(
                node->children[0], child_req, correlated_outer_tables, changed);
            return;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            if (node->children.size() != 1 || !node->children[0]) return;
            std::set<size_t> child_req = required_tables_above;
            for (const auto& o : static_cast<LogicalOrder*>(node.get())->orders) {
                CollectExprReferencedTablesNorm(o.expression.get(), child_req);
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
            auto bound_or_recurse_side = [&](std::unique_ptr<LogicalOperator>& side,
                                             const std::set<size_t>& side_needed,
                                             const std::set<size_t>& side_corr_outer) {
                if (side_needed.empty() &&
                    !IsProvablyAtMostOneRow(side.get()) &&
                    !SubtreeHasDelimGetNorm(side.get()) &&
                    !SubtreeReferencesAnyTableSet(side.get(), side_corr_outer) &&
                    SubtreeIsNonThrowingForEmptyPrune(side.get())) {
                    auto lim = std::make_unique<LogicalLimit>();
                    lim->limit_count = std::make_unique<BoundConstantExpression>(
                        core::Value::Bigint(1));
                    lim->estimated_cardinality =
                        std::min<size_t>(1, side->estimated_cardinality);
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
            decorrelate_detail::CollectExposedOutputTables(node->children[0].get(), left_tables);
            std::set<size_t> right_corr_outer = correlated_outer_tables;
            if (node->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
                auto* j = static_cast<LogicalComparisonJoin*>(node.get());
                if (j->null_aware_mark) return;
                for (const auto& c : j->conditions) {
                    CollectExprReferencedTablesNorm(c.get(), needed);
                }
                if (j->dependent ||
                    node->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                    node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
                    right_corr_outer.insert(left_tables.begin(), left_tables.end());
                    std::set<size_t> rhs_refs;
                    CollectSubtreeReferencedTablesNorm(node->children[1].get(), rhs_refs);
                    for (size_t t : rhs_refs) {
                        if (left_tables.count(t) > 0) needed.insert(t);
                    }
                    if (node->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                        node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
                        for (const auto& cb : static_cast<const LogicalDependentJoin*>(node.get())->correlated_columns) {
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
                    decorrelate_detail::CollectExposedOutputTables(node->children[1].get(), right_tables);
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
                    decorrelate_detail::CollectExposedOutputTables(node->children[1].get(), side_tables);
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

void BoundAllSemiAntiMarkUnusedBranches(std::unique_ptr<LogicalOperator>& plan, bool& changed) {
    if (!plan) return;
    for (auto& ch : plan->children) {
        BoundAllSemiAntiMarkUnusedBranches(ch, changed);
    }
    if ((plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
         plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
         plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
        plan->children.size() == 2 && plan->children[0] && plan->children[1]) {
        auto* j = static_cast<LogicalComparisonJoin*>(plan.get());
        if ((j->join_type == JOIN_SEMI || j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK) &&
            !j->null_aware_mark) {
            std::set<size_t> cond_req;
            for (const auto& c : j->conditions) {
                CollectExprReferencedTablesNorm(c.get(), cond_req);
            }
            std::set<size_t> outer_tables;
            if (j->dependent || plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
                decorrelate_detail::CollectExposedOutputTables(plan->children[0].get(), outer_tables);
            }
            BoundUnusedDuplicateInsensitiveBranches(
                plan->children[1], cond_req, outer_tables, changed);
        }
    }
}

void LiftOuterPassThroughProjectionsFromSpine(LogicalOperator* op,
                                              const std::set<size_t>& exposed_left_tables,
                                              const std::set<BindingKey>& pinned_above,
                                              std::map<BindingKey, ColumnBinding>& global_replacements,
                                              std::map<BindingKey, ColumnBinding>& local_replacements,
                                              bool& changed) {
    if (!op || exposed_left_tables.empty()) return;
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* proj = static_cast<LogicalProjection*>(op);
            for (size_t p = 0; p < proj->expressions.size(); ++p) {
                const BindingKey pkey{proj->table_index.index, p};
                if (pinned_above.count(pkey) > 0 || !proj->expressions[p] ||
                    proj->expressions[p]->type != ExpressionType::BOUND_COLUMN_REF) {
                    continue;
                }
                const auto* cr = static_cast<const BoundColumnRefExpression*>(proj->expressions[p].get());
                ColumnBinding target = cr->binding;
                auto rit = global_replacements.find({target.table_index.index, target.column_index.index});
                while (rit != global_replacements.end()) {
                    target = rit->second;
                    rit = global_replacements.find({target.table_index.index, target.column_index.index});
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
                for (const auto& o : static_cast<const LogicalOrder*>(op)->orders) {
                    CollectExprBindings(o.expression.get(), child_pinned);
                }
                LiftOuterPassThroughProjectionsFromSpine(
                    op->children[0].get(), exposed_left_tables, child_pinned,
                    global_replacements, local_replacements, changed);
            }
            return;
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            if (!lim->limit_with_ties && op->children.size() == 1) {
                std::set<BindingKey> child_pinned = pinned_above;
                CollectExprBindings(lim->limit_count.get(), child_pinned);
                CollectExprBindings(lim->limit_offset.get(), child_pinned);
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
            auto* j = static_cast<LogicalComparisonJoin*>(op);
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
                for (const auto& cond : j->conditions) {
                    CollectExprBindings(cond.get(), child_pinned);
                }
                CollectSubtreeBindingsNorm(op->children[1].get(), child_pinned);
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

void StripSemiAntiMarkRedundantLimit(std::unique_ptr<LogicalOperator>& right_child,
                                     bool can_strip_positive_limit,
                                     bool& changed) {
    std::unique_ptr<LogicalOperator>* slot = &right_child;
    while (*slot && (*slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           (*slot)->children.size() == 1) {
        const auto* proj = static_cast<const LogicalProjection*>(slot->get());
        bool safe = true;
        for (const auto& e : proj->expressions) {
            if (!IsNonThrowingExpr(e.get())) {
                safe = false;
                break;
            }
        }
        if (!safe) {
            return;
        }
        slot = &(*slot)->children[0];
    }
    if (!*slot || (*slot)->type != LogicalOperatorType::LOGICAL_LIMIT ||
        (*slot)->children.size() != 1 || !(*slot)->children[0]) {
        return;
    }
    auto* lim = static_cast<LogicalLimit*>(slot->get());
    if (lim->limit_with_ties || !IsZeroOrNullOffsetExpr(lim->limit_offset.get())) {
        return;
    }
    /* In PostgreSQL, LIMIT (including LIMIT ALL) inside a subquery acts as a
     * pull_up_subqueries barrier: do not strip it above a statically empty
     * child, otherwise the join collapses into a pull-up One-Time Filter: false
     * and erases throwing outer filters on the preserved/probing side. */
    if (SubtreeIsStaticallyEmptyPreDecorrelate(lim->children[0].get())) {
        return;
    }
    if (!lim->limit_count ||
        (lim->limit_count->type == ExpressionType::BOUND_CONSTANT &&
         static_cast<const BoundConstantExpression*>(lim->limit_count.get())->IsNull() &&
         !IsParamConst(static_cast<const BoundConstantExpression*>(lim->limit_count.get())))) {
        *slot = std::move(lim->children[0]);
        changed = true;
        return;
    }
    int64_t cnt = -1;
    if (!TryExtractConstNonNegInt64(lim->limit_count.get(), cnt)) {
        return;
    }
    if (cnt >= 1 && can_strip_positive_limit &&
        SubtreeIsNonThrowingForEmptyPrune(lim->children[0].get())) {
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

void PrepareDependentJoinsForDecorrelation(std::unique_ptr<LogicalOperator>& plan,
                                           const std::set<size_t>& ancestor_outer_tables,
                                           std::map<BindingKey, ColumnBinding>& replacements,
                                           bool& changed) {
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
        decorrelate_detail::CollectExposedOutputTables(plan->children[0].get(), child_outer_tables);
        PrepareDependentJoinsForDecorrelation(
            plan->children[1], child_outer_tables, replacements, changed);
    } else {
        for (auto& ch : plan->children) {
            PrepareDependentJoinsForDecorrelation(ch, ancestor_outer_tables, replacements, changed);
        }
    }

    if ((plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
         plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
         plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
        plan->children.size() != 2 || !plan->children[0] || !plan->children[1]) {
        return;
    }

    auto* join = static_cast<LogicalComparisonJoin*>(plan.get());
    if ((join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI || join->join_type == JOIN_MARK) &&
        !join->null_aware_mark) {
        StripSemiAntiMarkRedundantLimit(plan->children[1], join->conditions.empty(), changed);
        StripSemiAntiMarkRedundantDistinct(plan->children[1], join->conditions, changed);
        if ((join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI) &&
            SubtreeIsStaticallyEmptyPreDecorrelate(plan->children[1].get()) &&
            SubtreeIsNonThrowingForEmptyPrune(plan->children[1].get()) &&
            (SubtreeIsPullUpEmptyNorm(plan->children[1].get()) ||
             SubtreeIsNonThrowingForEmptyPrune(plan->children[0].get()))) {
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
    auto* dependent_join = static_cast<LogicalDependentJoin*>(plan.get());
    std::set<size_t> exposed_left_tables;
    decorrelate_detail::CollectExposedOutputTables(plan->children[0].get(), exposed_left_tables);
    std::set<size_t> hoistable_outer_tables = ancestor_outer_tables;
    hoistable_outer_tables.insert(exposed_left_tables.begin(), exposed_left_tables.end());
    if (hoistable_outer_tables.empty()) {
        return;
    }

    const bool has_top_ungrouped_agg =
        (decorrelate_detail::FindTopUngroupedAggregate(plan->children[1].get(), nullptr) != nullptr);

    auto refresh_branch_guard = [&]() {
        if (!dependent_join->has_branch_guard) {
            return;
        }
        for (const auto& c : join->conditions) {
            if (!IsNonThrowingExpr(c.get())) {
                return;
            }
        }
        if ((join->join_type != JOIN_SINGLE || IsProvablyAtMostOneRow(plan->children[1].get())) &&
            SubtreeIsNonThrowingForEmptyPrune(plan->children[1].get())) {
            dependent_join->has_branch_guard = false;
            changed = true;
        }
    };
    refresh_branch_guard();

    /* Hoist uncorrelated scalar JOIN_SINGLE subqueries (InitPlans) out of
     * JOIN_INNER / JOIN_SEMI dependent subtrees onto children[0] FIRST, so
     * SubPlan-level One-Time Filters referencing (InitPlan, outer_cols) can be
     * hoisted together in their original evaluation order. */
    if (!has_top_ungrouped_agg && !join->null_aware_mark &&
        (join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI)) {
        const bool allow_proj_refs = (join->join_type == JOIN_INNER);
        std::vector<std::unique_ptr<LogicalOperator>> hoisted_singles;
        HoistUncorrelatedSingleJoinsFromSpine(
            plan->children[1], plan->children[1].get(), hoistable_outer_tables,
            allow_proj_refs, hoisted_singles);
        if (!hoisted_singles.empty()) {
            for (auto& single_op : hoisted_singles) {
                decorrelate_detail::CollectExposedOutputTables(single_op->children[1].get(), exposed_left_tables);
                decorrelate_detail::CollectExposedOutputTables(single_op->children[1].get(), hoistable_outer_tables);
                single_op->estimated_cardinality = plan->children[0]->estimated_cardinality;
                single_op->children[0] = std::move(plan->children[0]);
                plan->children[0] = std::move(single_op);
            }
            changed = true;
            refresh_branch_guard();
        }
    }

    /* Hoist outer-only filter conjuncts out of JOIN_INNER / JOIN_SEMI
     * dependent subtrees so inner LIMIT/JOIN blocks can become uncorrelated.
     * Preserve outer-only branch guards inside children[1] when has_branch_guard
     * remains active so FlattenDependentJoinWithDelimGet gates throwing leaves. */
    if (!has_top_ungrouped_agg && !join->null_aware_mark &&
        !dependent_join->has_branch_guard &&
        (join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI)) {
        std::vector<std::unique_ptr<Expression>> hoisted;
        const bool outer_has_throwing =
            !SubtreeIsNonThrowingForEmptyPrune(plan->children[0].get());
        HoistOuterOnlyFiltersFromSpine(
            plan->children[1].get(), hoistable_outer_tables, hoisted,
            /*allow_top_throwing=*/true, outer_has_throwing);
        if (!hoisted.empty()) {
            auto left_flt = std::make_unique<LogicalFilter>();
            left_flt->estimated_cardinality = plan->children[0]->estimated_cardinality;
            left_flt->expressions = std::move(hoisted);
            left_flt->children.push_back(std::move(plan->children[0]));
            plan->children[0] = std::move(left_flt);
            changed = true;
        }
    }

    /* Lift outer-only BoundColumnRef pass-through expressions out of projections
     * along the non-nullable spine of JOIN_INNER / JOIN_SEMI / JOIN_ANTI / JOIN_MARK
     * dependent subtrees so wide/TOAST outer columns, hoisted scalar subqueries,
     * and pass-through LATERAL aliases never force fake correlation. */
    if (!has_top_ungrouped_agg && !join->null_aware_mark &&
        (join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI ||
         join->join_type == JOIN_ANTI || join->join_type == JOIN_MARK)) {
        std::set<BindingKey> pinned_above;
        std::map<BindingKey, ColumnBinding> local_replacements;
        const std::set<size_t>& lift_tables =
            (join->join_type == JOIN_INNER) ? exposed_left_tables : hoistable_outer_tables;
        LiftOuterPassThroughProjectionsFromSpine(
            plan->children[1].get(), lift_tables, pinned_above,
            replacements, local_replacements, changed);
        if (!local_replacements.empty()) {
            RemapPlanColumnBindings(plan->children[1].get(), local_replacements);
        }
    }

    if (!replacements.empty()) {
        for (auto& cond : join->conditions) {
            RemapExpressionBindings(cond.get(), replacements);
        }
    }

    if ((join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI || join->join_type == JOIN_MARK) &&
        !join->null_aware_mark) {
        std::set<size_t> cond_req;
        for (const auto& c : join->conditions) {
            CollectExprReferencedTablesNorm(c.get(), cond_req);
        }
        BoundUnusedDuplicateInsensitiveBranches(
            plan->children[1], cond_req, hoistable_outer_tables, changed);
    }

    /* If no outer references remain inside children[1], convert directly into a
     * non-dependent comparison join or cross product before DELIM_GET/WINDOW. */
    if (!dependent_join->has_branch_guard &&
        join->join_type != JOIN_MARK &&
        !SubtreeReferencesAnyTableSet(plan->children[1].get(), exposed_left_tables)) {
        join->dependent = false;
        dependent_join->perform_delim = false;
        dependent_join->correlated_columns.clear();
        if (join->join_type == JOIN_INNER && join->conditions.empty()) {
            auto cp = std::make_unique<LogicalCrossProduct>();
            cp->estimated_cardinality =
                std::max<size_t>(1, plan->children[0]->estimated_cardinality) *
                std::max<size_t>(1, plan->children[1]->estimated_cardinality);
            cp->children.push_back(std::move(plan->children[0]));
            cp->children.push_back(std::move(plan->children[1]));
            plan = std::move(cp);
        } else {
            plan->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
        }
        changed = true;
    }
}

struct PropagatedConst {
    const BoundConstantExpression* expr = nullptr;
    bool force_runtime_derived = false;
};

using ConstMap = std::map<BindingKey, PropagatedConst>;

void MarkPropagatedConstsRuntimeDerived(ConstMap& cmap) {
    for (auto& kv : cmap) {
        kv.second.force_runtime_derived = true;
    }
}

void RewriteExprWithConstMap(std::unique_ptr<Expression>& expr_ptr, const ConstMap& cmap, bool& changed) {
    if (!expr_ptr || cmap.empty()) return;
    Expression* e = expr_ptr.get();
    switch (e->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* cr = static_cast<const BoundColumnRefExpression*>(e);
            auto it = cmap.find({cr->binding.table_index.index, cr->binding.column_index.index});
            if (it != cmap.end() && it->second.expr != nullptr &&
                it->second.expr->return_type.ExactEquals(cr->return_type)) {
                auto cloned = it->second.expr->Clone();
                if (cloned) {
                    if (it->second.force_runtime_derived) {
                        cloned->runtime_derived = true;
                        cloned->from_not_null_test = false;
                    }
                    expr_ptr = std::move(cloned);
                    changed = true;
                }
            }
            return;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<BoundFunctionExpression*>(e);
            for (auto& ch : fn->children) RewriteExprWithConstMap(ch, cmap, changed);
            RewriteExprWithConstMap(fn->filter_expr, cmap, changed);
            return;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<BoundAggregateExpression*>(e);
            for (auto& ch : agg->children) RewriteExprWithConstMap(ch, cmap, changed);
            RewriteExprWithConstMap(agg->filter_expr, cmap, changed);
            for (auto& ok : agg->order_by) RewriteExprWithConstMap(ok.expr, cmap, changed);
            for (auto& da : agg->direct_args) RewriteExprWithConstMap(da, cmap, changed);
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION:
            for (auto& ch : static_cast<BoundConjunctionExpression*>(e)->children) {
                RewriteExprWithConstMap(ch, cmap, changed);
            }
            return;
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(e);
            for (auto& chk : c->case_checks) {
                RewriteExprWithConstMap(chk.when_expr, cmap, changed);
                RewriteExprWithConstMap(chk.then_expr, cmap, changed);
            }
            RewriteExprWithConstMap(c->else_expr, cmap, changed);
            return;
        }
        case ExpressionType::BOUND_CAST:
            RewriteExprWithConstMap(static_cast<BoundCastExpression*>(e)->child, cmap, changed);
            return;
        default:
            return;
    }
}

bool IsRewritableConstColRef(const Expression* e, const ConstMap& cmap) {
    if (!e || e->type != ExpressionType::BOUND_COLUMN_REF) return false;
    const auto* cr = static_cast<const BoundColumnRefExpression*>(e);
    auto it = cmap.find({cr->binding.table_index.index, cr->binding.column_index.index});
    return it != cmap.end() && it->second.expr != nullptr &&
           it->second.expr->return_type.ExactEquals(cr->return_type);
}

bool IsPureConstantOrderExpr(const Expression* e) {
    if (!e || e->type != ExpressionType::BOUND_CONSTANT) return false;
    return !IsParamConst(static_cast<const BoundConstantExpression*>(e));
}

ConstMap PropagateNonNullableProjectionConstants(LogicalOperator* op,
                                                 bool& changed,
                                                 bool under_limit_with_ties = false) {
    if (!op) return {};
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* proj = static_cast<LogicalProjection*>(op);
            ConstMap child_map = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(
                      op->children[0].get(), changed, under_limit_with_ties)
                : ConstMap{};
            for (auto& e : proj->expressions) {
                RewriteExprWithConstMap(e, child_map, changed);
            }
            ConstMap out;
            for (size_t idx = 0; idx < proj->expressions.size(); ++idx) {
                if (proj->expressions[idx] &&
                    proj->expressions[idx]->type == ExpressionType::BOUND_CONSTANT) {
                    const auto* c = static_cast<const BoundConstantExpression*>(proj->expressions[idx].get());
                    if (!IsParamConst(c) && c->return_type.IsValid()) {
                        out[{proj->table_index.index, idx}] = PropagatedConst{c, false};
                    }
                }
            }
            return out;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
                : ConstMap{};
            for (auto& e : static_cast<LogicalFilter*>(op)->expressions) {
                RewriteExprWithConstMap(e, m, changed);
            }
            return m;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
                : ConstMap{};
            auto* ord = static_cast<LogicalOrder*>(op);
            bool preserve_one_col_ref = false;
            if (under_limit_with_ties && !ord->orders.empty()) {
                bool all_const_after_rewrite = true;
                bool has_bare_col_ref = false;
                for (const auto& o : ord->orders) {
                    if (o.expression && o.expression->type == ExpressionType::BOUND_COLUMN_REF) {
                        has_bare_col_ref = true;
                    }
                    if (!IsPureConstantOrderExpr(o.expression.get()) &&
                        !IsRewritableConstColRef(o.expression.get(), m)) {
                        all_const_after_rewrite = false;
                        break;
                    }
                }
                preserve_one_col_ref = all_const_after_rewrite && has_bare_col_ref;
            }
            bool skipped_first_col_ref = false;
            for (auto& o : ord->orders) {
                if (preserve_one_col_ref && !skipped_first_col_ref &&
                    o.expression && o.expression->type == ExpressionType::BOUND_COLUMN_REF) {
                    skipped_first_col_ref = true;
                    continue;
                }
                RewriteExprWithConstMap(o.expression, m, changed);
            }
            return m;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
                : ConstMap{};
            for (auto& e : static_cast<LogicalDistinct*>(op)->expressions) {
                if (e && e->type != ExpressionType::BOUND_COLUMN_REF) {
                    RewriteExprWithConstMap(e, m, changed);
                }
            }
            MarkPropagatedConstsRuntimeDerived(m);
            return m;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
                : ConstMap{};
            auto* win = static_cast<LogicalWindow*>(op);
            for (auto& p : win->partitions) RewriteExprWithConstMap(p, m, changed);
            for (auto& o : win->orders) RewriteExprWithConstMap(o.expression, m, changed);
            for (auto& w : win->window_exprs) {
                for (auto& a : w.args) RewriteExprWithConstMap(a, m, changed);
                RewriteExprWithConstMap(w.filter_expr, m, changed);
            }
            MarkPropagatedConstsRuntimeDerived(m);
            return m;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* lim = static_cast<LogicalLimit*>(op);
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(
                      op->children[0].get(), changed, lim->limit_with_ties)
                : ConstMap{};
            RewriteExprWithConstMap(lim->limit_count, m, changed);
            RewriteExprWithConstMap(lim->limit_offset, m, changed);
            /* Subquery pull-up barriers (LIMIT / WINDOW / DISTINCT) remain
             * unpulled SubqueryScans in PostgreSQL, so constants propagated
             * above them fold as runtime-derived filters rather than plan-time
             * contradictions that discard throwing child projections. */
            MarkPropagatedConstsRuntimeDerived(m);
            return m;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
                : ConstMap{};
            RewriteExprWithConstMap(static_cast<LogicalExpandRows*>(op)->repeat_count, m, changed);
            return m;
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
            if (op->children.size() != 2) return {};
            ConstMap lm = PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false);
            ConstMap rm = PropagateNonNullableProjectionConstants(op->children[1].get(), changed, false);
            lm.insert(rm.begin(), rm.end());
            return lm;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            if (op->children.size() != 2) return {};
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            ConstMap lm = PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false);
            ConstMap rm = PropagateNonNullableProjectionConstants(op->children[1].get(), changed, false);
            ConstMap cond_map = lm;
            cond_map.insert(rm.begin(), rm.end());
            for (auto& c : j->conditions) {
                RewriteExprWithConstMap(c, cond_map, changed);
            }
            if (j->join_type == JOIN_INNER) {
                return cond_map;
            }
            if (j->join_type == JOIN_LEFT || j->join_type == JOIN_SEMI ||
                j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK ||
                j->join_type == JOIN_SINGLE) {
                return lm;
            }
            if (j->join_type == JOIN_RIGHT) {
                return rm;
            }
            return {};
        }
        default: {
            for (auto& ch : op->children) {
                (void) PropagateNonNullableProjectionConstants(ch.get(), changed, false);
            }
            return {};
        }
    }
}

} // namespace

void PlannerNormalizer::RunPass(PlannerPass pass, std::unique_ptr<LogicalOperator>& plan, bool& changed) {
    if (!plan) {
        return;
    }

    switch (pass) {
        case PlannerPass::DECORRELATE_DEPENDENT_JOIN: {
            DecorrelateDependentJoin decorrelate_dependent_join(stats_provider_);
            plan = decorrelate_dependent_join.Optimize(std::move(plan), &changed);
            return;
        }
        case PlannerPass::EXISTS_STYLE_MARK_CLEANUP:
            plan = NormalizeExistsStyleMarkJoins(std::move(plan), &changed);
            return;
        case PlannerPass::REDUNDANT_DELIM_CLEANUP:
            plan = CleanupRedundantDelimJoins(std::move(plan), &changed);
            return;
    }
}

void PlannerNormalizer::RunSubqueryCleanupLoop(std::unique_ptr<LogicalOperator>& plan, bool& changed) {
    for (size_t iteration = 0; iteration < MAX_SUBQUERY_CLEANUP_ITERATIONS; ++iteration) {
        bool iteration_changed = false;
        RunPass(PlannerPass::EXISTS_STYLE_MARK_CLEANUP, plan, iteration_changed);
        RunPass(PlannerPass::REDUNDANT_DELIM_CLEANUP, plan, iteration_changed);
        if (!iteration_changed) {
            return;
        }
        changed = true;
    }
}

std::unique_ptr<LogicalOperator> PlannerNormalizer::Normalize(std::unique_ptr<LogicalOperator> plan) {
    if (!plan) {
        return nullptr;
    }

    /* Match PostgreSQL's remove_unused_subquery_outputs before constant-NULL folding
     * collapses live CASE/boolean expressions that reference scalar SubPlans. */
    {
        RemoveUnusedColumns initial_dead_output_pruner(/*allow_unsafe_single_prune=*/true);
        plan = initial_dead_output_pruner.Optimize(std::move(plan));
    }
    RemoveUnusedColumns remove_unused_columns(/*allow_unsafe_single_prune=*/false);
    for (size_t iteration = 0; iteration < MAX_PLANNER_NORMALIZATION_ROUNDS; ++iteration) {
        bool iteration_changed = false;
        (void) PropagateNonNullableProjectionConstants(plan.get(), iteration_changed);
        FoldConstantNullExpressionsInPlan(plan.get());
        PruneConstantOrderKeysInPlan(plan);
        RunPass(PlannerPass::EXISTS_STYLE_MARK_CLEANUP, plan, iteration_changed);
        plan = remove_unused_columns.Optimize(std::move(plan));
        std::map<BindingKey, ColumnBinding> lifted_replacements;
        const std::set<size_t> empty_outer_tables;
        bool prep_changed = false;
        PrepareDependentJoinsForDecorrelation(plan, empty_outer_tables, lifted_replacements, prep_changed);
        if (prep_changed) {
            iteration_changed = true;
        }
        if (!lifted_replacements.empty()) {
            RemapPlanColumnBindings(plan.get(), lifted_replacements);
        }
        if (prep_changed || !lifted_replacements.empty()) {
            plan = remove_unused_columns.Optimize(std::move(plan));
        }
        RunPass(PlannerPass::DECORRELATE_DEPENDENT_JOIN, plan, iteration_changed);
        RunSubqueryCleanupLoop(plan, iteration_changed);
        BoundAllSemiAntiMarkUnusedBranches(plan, iteration_changed);
        if (!iteration_changed) {
            break;
        }
    }
    plan = remove_unused_columns.Optimize(std::move(plan));
    return plan;
}

} // namespace yaap
