#include "planner_normalizer.hpp"

#include "decorrelate_dependent_join.hpp"
#include "decorrelate_internal.hpp"
#include "decorrelate_rewrite_utils.hpp"
#include "delim_join_cleanup.hpp"
#include "mark_join_cleanup.hpp"
#include "optimizer/logical/constant_null_folding.hpp"
#include "optimizer/logical/filter_rewrite_utils.hpp"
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
                (op->children.size() != 2 ||
                 !op->children[1] ||
                 op->children[1]->type != LogicalOperatorType::LOGICAL_LIMIT ||
                 static_cast<const LogicalLimit*>(op->children[1].get())->limit_with_ties)) {
                /* Only allow JOIN_SINGLE when provably <= 1 row (LIMIT 1 or scalar agg). */
                const LogicalOperator* rhs = (op->children.size() == 2) ? op->children[1].get() : nullptr;
                while (rhs && (rhs->type == LogicalOperatorType::LOGICAL_PROJECTION ||
                               rhs->type == LogicalOperatorType::LOGICAL_FILTER)) {
                    rhs = rhs->children.empty() ? nullptr : rhs->children[0].get();
                }
                bool ok_single = false;
                if (rhs && rhs->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
                    static_cast<const LogicalAggregate*>(rhs)->groups.empty()) {
                    ok_single = true;
                } else if (rhs && rhs->type == LogicalOperatorType::LOGICAL_LIMIT &&
                           !static_cast<const LogicalLimit*>(rhs)->limit_with_ties) {
                    int64_t lv = -1;
                    if (TryExtractConstNonNegInt64(
                            static_cast<const LogicalLimit*>(rhs)->limit_count.get(), lv) &&
                        lv <= 1) {
                        ok_single = true;
                    }
                }
                if (!ok_single) {
                    return false;
                }
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DUMMY:
        case LogicalOperatorType::LOGICAL_VALUES:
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

void RewriteExprBindingsWithMap(Expression* e, const std::map<BindingKey, ColumnBinding>& rep) {
    if (!e || rep.empty()) return;
    switch (e->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* cr = static_cast<BoundColumnRefExpression*>(e);
            auto it = rep.find({cr->binding.table_index.index, cr->binding.column_index.index});
            if (it != rep.end()) {
                cr->binding = it->second;
            }
            return;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<BoundFunctionExpression*>(e);
            for (auto& ch : fn->children) RewriteExprBindingsWithMap(ch.get(), rep);
            RewriteExprBindingsWithMap(fn->filter_expr.get(), rep);
            return;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<BoundAggregateExpression*>(e);
            for (auto& ch : agg->children) RewriteExprBindingsWithMap(ch.get(), rep);
            RewriteExprBindingsWithMap(agg->filter_expr.get(), rep);
            for (auto& ok : agg->order_by) RewriteExprBindingsWithMap(ok.expr.get(), rep);
            for (auto& da : agg->direct_args) RewriteExprBindingsWithMap(da.get(), rep);
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION:
            for (auto& ch : static_cast<BoundConjunctionExpression*>(e)->children) {
                RewriteExprBindingsWithMap(ch.get(), rep);
            }
            return;
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(e);
            for (auto& chk : c->case_checks) {
                RewriteExprBindingsWithMap(chk.when_expr.get(), rep);
                RewriteExprBindingsWithMap(chk.then_expr.get(), rep);
            }
            RewriteExprBindingsWithMap(c->else_expr.get(), rep);
            return;
        }
        case ExpressionType::BOUND_CAST:
            RewriteExprBindingsWithMap(static_cast<BoundCastExpression*>(e)->child.get(), rep);
            return;
        default:
            return;
    }
}

void RewritePlanBindingsWithMap(LogicalOperator* op, const std::map<BindingKey, ColumnBinding>& rep) {
    if (!op || rep.empty()) return;
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            for (auto& e : static_cast<LogicalGet*>(op)->filters) RewriteExprBindingsWithMap(e.get(), rep);
            break;
        case LogicalOperatorType::LOGICAL_VALUES:
            for (auto& r : static_cast<LogicalValues*>(op)->rows) {
                for (auto& e : r) RewriteExprBindingsWithMap(e.get(), rep);
            }
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            for (auto& e : static_cast<LogicalFilter*>(op)->expressions) RewriteExprBindingsWithMap(e.get(), rep);
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            for (auto& e : static_cast<LogicalProjection*>(op)->expressions) RewriteExprBindingsWithMap(e.get(), rep);
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* agg = static_cast<LogicalAggregate*>(op);
            for (auto& e : agg->groups) RewriteExprBindingsWithMap(e.get(), rep);
            for (auto& e : agg->expressions) RewriteExprBindingsWithMap(e.get(), rep);
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            for (auto& e : j->conditions) RewriteExprBindingsWithMap(e.get(), rep);
            if (op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
                auto* dj = static_cast<LogicalDependentJoin*>(op);
                for (auto& cb : dj->correlated_columns) {
                    auto it = rep.find({cb.table_index.index, cb.column_index.index});
                    if (it != rep.end()) cb = it->second;
                }
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER:
            for (auto& o : static_cast<LogicalOrder*>(op)->orders) RewriteExprBindingsWithMap(o.expression.get(), rep);
            break;
        case LogicalOperatorType::LOGICAL_DISTINCT:
            for (auto& e : static_cast<LogicalDistinct*>(op)->expressions) RewriteExprBindingsWithMap(e.get(), rep);
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* win = static_cast<LogicalWindow*>(op);
            for (auto& e : win->partitions) RewriteExprBindingsWithMap(e.get(), rep);
            for (auto& o : win->orders) RewriteExprBindingsWithMap(o.expression.get(), rep);
            for (auto& w : win->window_exprs) {
                for (auto& a : w.args) RewriteExprBindingsWithMap(a.get(), rep);
                RewriteExprBindingsWithMap(w.filter_expr.get(), rep);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* lim = static_cast<LogicalLimit*>(op);
            RewriteExprBindingsWithMap(lim->limit_count.get(), rep);
            RewriteExprBindingsWithMap(lim->limit_offset.get(), rep);
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            RewriteExprBindingsWithMap(static_cast<LogicalExpandRows*>(op)->repeat_count.get(), rep);
            break;
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            auto* dg = static_cast<LogicalDelimGet*>(op);
            for (auto& cb : dg->outer_bindings) {
                auto it = rep.find({cb.table_index.index, cb.column_index.index});
                if (it != rep.end()) cb = it->second;
            }
            break;
        }
        default:
            break;
    }
    for (auto& ch : op->children) {
        RewritePlanBindingsWithMap(ch.get(), rep);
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

void HoistOuterOnlyFiltersFromSpine(LogicalOperator* op,
                                    const std::set<size_t>& exposed_left_tables,
                                    std::vector<std::unique_ptr<Expression>>& hoisted) {
    if (!op || exposed_left_tables.empty()) {
        return;
    }
    auto extract_from_list = [&](std::vector<std::unique_ptr<Expression>>& exprs) {
        SplitConjunctionList(exprs);
        std::vector<std::unique_ptr<Expression>> kept;
        kept.reserve(exprs.size());
        for (auto& e : exprs) {
            if (e &&
                ExpressionReferencesAnyAllowedTable(e.get(), exposed_left_tables) &&
                ExpressionReferencesOnlyAllowedTables(e.get(), exposed_left_tables) &&
                IsNonThrowingExpr(e.get())) {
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
            extract_from_list(static_cast<LogicalFilter*>(op)->expressions);
            if (op->children.size() == 1) {
                HoistOuterOnlyFiltersFromSpine(op->children[0].get(), exposed_left_tables, hoisted);
            }
            return;
        case LogicalOperatorType::LOGICAL_GET:
            extract_from_list(static_cast<LogicalGet*>(op)->filters);
            return;
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
            if (op->children.size() == 1) {
                HoistOuterOnlyFiltersFromSpine(op->children[0].get(), exposed_left_tables, hoisted);
            }
            return;
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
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
            auto* j = static_cast<LogicalComparisonJoin*>(op);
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

void HoistUncorrelatedSingleJoinsFromSpine(std::unique_ptr<LogicalOperator>& node,
                                           const std::set<size_t>& outer_tables,
                                           std::vector<std::unique_ptr<LogicalOperator>>& hoisted_singles) {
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
            const auto* lim = static_cast<const LogicalLimit*>(node.get());
            if (!lim->limit_with_ties && node->children.size() == 1) {
                HoistUncorrelatedSingleJoinsFromSpine(node->children[0], outer_tables, hoisted_singles);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(node.get());
            if (node->children.size() != 2 || !node->children[0] || !node->children[1]) {
                return;
            }
            if (j->join_type == JOIN_SINGLE && !j->dependent && !j->has_mark_index && j->conditions.empty()) {
                HoistUncorrelatedSingleJoinsFromSpine(node->children[0], outer_tables, hoisted_singles);
                std::set<size_t> forbidden = outer_tables;
                decorrelate_detail::CollectExposedOutputTables(node->children[0].get(), forbidden);
                if (!SubtreeReferencesAnyTableSet(node->children[1].get(), forbidden)) {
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

void StripSemiAntiMarkRedundantLimit(std::unique_ptr<LogicalOperator>& right_child, bool& changed) {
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
    if (cnt >= 1) {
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
        StripSemiAntiMarkRedundantLimit(plan->children[1], changed);
        if ((join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI) &&
            SubtreeIsStaticallyEmptyPreDecorrelate(plan->children[1].get()) &&
            SubtreeIsNonThrowingForEmptyPrune(plan->children[1].get())) {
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

    /* Hoist outer-only non-throwing filter conjuncts out of JOIN_INNER / JOIN_SEMI
     * dependent subtrees so inner LIMIT/JOIN blocks can become uncorrelated. */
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

    /* Hoist uncorrelated scalar JOIN_SINGLE subqueries out of JOIN_INNER
     * dependent subtrees onto children[0] so scalar subqueries evaluate once per
     * outer tuple instead of across the inner Cartesian/range fanout, and allow
     * top_proj lifting below to remove them from the dependent inner projection. */
    if (!has_top_ungrouped_agg && join->join_type == JOIN_INNER) {
        std::vector<std::unique_ptr<LogicalOperator>> hoisted_singles;
        HoistUncorrelatedSingleJoinsFromSpine(plan->children[1], hoistable_outer_tables, hoisted_singles);
        if (!hoisted_singles.empty()) {
            for (auto& single_op : hoisted_singles) {
                decorrelate_detail::CollectExposedOutputTables(single_op->children[1].get(), exposed_left_tables);
                decorrelate_detail::CollectExposedOutputTables(single_op->children[1].get(), hoistable_outer_tables);
                single_op->estimated_cardinality = plan->children[0]->estimated_cardinality;
                single_op->children[0] = std::move(plan->children[0]);
                plan->children[0] = std::move(single_op);
            }
            changed = true;
        }
    }

    /* Lift outer-only BoundColumnRef pass-through expressions out of JOIN_INNER
     * dependent join's top LogicalProjection so wide/TOAST outer columns never
     * enter DELIM_GET or force fake correlation across inner LIMITs. */
    if (!has_top_ungrouped_agg && join->join_type == JOIN_INNER) {
        std::set<BindingKey> pinned_above_proj;
        LogicalOperator* cur = plan->children[1].get();
        while (cur && cur->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            if (cur->type == LogicalOperatorType::LOGICAL_LIMIT &&
                !static_cast<const LogicalLimit*>(cur)->limit_with_ties &&
                cur->children.size() == 1) {
                const auto* lim = static_cast<const LogicalLimit*>(cur);
                CollectExprBindings(lim->limit_count.get(), pinned_above_proj);
                CollectExprBindings(lim->limit_offset.get(), pinned_above_proj);
                cur = cur->children[0].get();
            } else if (cur->type == LogicalOperatorType::LOGICAL_FILTER && cur->children.size() == 1) {
                for (const auto& e : static_cast<const LogicalFilter*>(cur)->expressions) {
                    CollectExprBindings(e.get(), pinned_above_proj);
                }
                cur = cur->children[0].get();
            } else if (cur->type == LogicalOperatorType::LOGICAL_ORDER && cur->children.size() == 1) {
                for (const auto& o : static_cast<const LogicalOrder*>(cur)->orders) {
                    CollectExprBindings(o.expression.get(), pinned_above_proj);
                }
                cur = cur->children[0].get();
            } else {
                cur = nullptr;
            }
        }
        if (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            auto* top_proj = static_cast<LogicalProjection*>(cur);
            for (size_t p = 0; p < top_proj->expressions.size(); ++p) {
                const BindingKey pkey{top_proj->table_index.index, p};
                if (pinned_above_proj.count(pkey) > 0 || !top_proj->expressions[p] ||
                    top_proj->expressions[p]->type != ExpressionType::BOUND_COLUMN_REF) {
                    continue;
                }
                const auto* cr = static_cast<const BoundColumnRefExpression*>(top_proj->expressions[p].get());
                ColumnBinding target = cr->binding;
                auto rit = replacements.find({target.table_index.index, target.column_index.index});
                while (rit != replacements.end()) {
                    target = rit->second;
                    rit = replacements.find({target.table_index.index, target.column_index.index});
                }
                if (exposed_left_tables.count(target.table_index.index) == 0) {
                    continue;
                }
                replacements[pkey] = target;
                top_proj->expressions[p] = std::make_unique<BoundConstantExpression>(
                    core::Value::Null(cr->return_type));
                changed = true;
            }
        }
    }

    if (!replacements.empty()) {
        for (auto& cond : join->conditions) {
            RewriteExprBindingsWithMap(cond.get(), replacements);
        }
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

using ConstMap = std::map<BindingKey, const BoundConstantExpression*>;

void RewriteExprWithConstMap(std::unique_ptr<Expression>& expr_ptr, const ConstMap& cmap, bool& changed) {
    if (!expr_ptr || cmap.empty()) return;
    Expression* e = expr_ptr.get();
    switch (e->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* cr = static_cast<const BoundColumnRefExpression*>(e);
            auto it = cmap.find({cr->binding.table_index.index, cr->binding.column_index.index});
            if (it != cmap.end() && it->second != nullptr &&
                it->second->return_type.ExactEquals(cr->return_type)) {
                auto cloned = it->second->Copy();
                if (cloned) {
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

ConstMap PropagateNonNullableProjectionConstants(LogicalOperator* op, bool& changed) {
    if (!op) return {};
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* proj = static_cast<LogicalProjection*>(op);
            ConstMap child_map = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed)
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
                        out[{proj->table_index.index, idx}] = c;
                    }
                }
            }
            return out;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed)
                : ConstMap{};
            for (auto& e : static_cast<LogicalFilter*>(op)->expressions) {
                RewriteExprWithConstMap(e, m, changed);
            }
            return m;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed)
                : ConstMap{};
            for (auto& o : static_cast<LogicalOrder*>(op)->orders) {
                RewriteExprWithConstMap(o.expression, m, changed);
            }
            return m;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed)
                : ConstMap{};
            for (auto& e : static_cast<LogicalDistinct*>(op)->expressions) {
                RewriteExprWithConstMap(e, m, changed);
            }
            return m;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed)
                : ConstMap{};
            auto* win = static_cast<LogicalWindow*>(op);
            for (auto& p : win->partitions) RewriteExprWithConstMap(p, m, changed);
            for (auto& o : win->orders) RewriteExprWithConstMap(o.expression, m, changed);
            for (auto& w : win->window_exprs) {
                for (auto& a : w.args) RewriteExprWithConstMap(a, m, changed);
                RewriteExprWithConstMap(w.filter_expr, m, changed);
            }
            return m;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed)
                : ConstMap{};
            auto* lim = static_cast<LogicalLimit*>(op);
            RewriteExprWithConstMap(lim->limit_count, m, changed);
            RewriteExprWithConstMap(lim->limit_offset, m, changed);
            return m;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            ConstMap m = !op->children.empty()
                ? PropagateNonNullableProjectionConstants(op->children[0].get(), changed)
                : ConstMap{};
            RewriteExprWithConstMap(static_cast<LogicalExpandRows*>(op)->repeat_count, m, changed);
            return m;
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
            if (op->children.size() != 2) return {};
            ConstMap lm = PropagateNonNullableProjectionConstants(op->children[0].get(), changed);
            ConstMap rm = PropagateNonNullableProjectionConstants(op->children[1].get(), changed);
            lm.insert(rm.begin(), rm.end());
            return lm;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            if (op->children.size() != 2) return {};
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            ConstMap lm = PropagateNonNullableProjectionConstants(op->children[0].get(), changed);
            ConstMap rm = PropagateNonNullableProjectionConstants(op->children[1].get(), changed);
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
                (void) PropagateNonNullableProjectionConstants(ch.get(), changed);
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

    RemoveUnusedColumns remove_unused_columns;
    for (size_t iteration = 0; iteration < MAX_PLANNER_NORMALIZATION_ROUNDS; ++iteration) {
        bool iteration_changed = false;
        (void) PropagateNonNullableProjectionConstants(plan.get(), iteration_changed);
        FoldConstantNullExpressionsInPlan(plan.get());
        RunPass(PlannerPass::EXISTS_STYLE_MARK_CLEANUP, plan, iteration_changed);
        plan = remove_unused_columns.Optimize(std::move(plan));
        std::map<BindingKey, ColumnBinding> lifted_replacements;
        const std::set<size_t> empty_outer_tables;
        PrepareDependentJoinsForDecorrelation(plan, empty_outer_tables, lifted_replacements, iteration_changed);
        if (!lifted_replacements.empty()) {
            RewritePlanBindingsWithMap(plan.get(), lifted_replacements);
            plan = remove_unused_columns.Optimize(std::move(plan));
        }
        RunPass(PlannerPass::DECORRELATE_DEPENDENT_JOIN, plan, iteration_changed);
        RunSubqueryCleanupLoop(plan, iteration_changed);
        if (!iteration_changed) {
            break;
        }
    }
    plan = remove_unused_columns.Optimize(std::move(plan));
    return plan;
}

} // namespace yaap
