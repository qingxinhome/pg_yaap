#include "optimizer_core.hpp"

#include "optimizer/logical_operator.hpp"
#include "optimizer/logical/logical_utils.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

using BindingKey = std::pair<size_t, size_t>;

BindingKey ToBindingKey(const ColumnBinding& binding) {
    return {binding.table_index.index, binding.column_index.index};
}

size_t FindMaxTableIndex(const LogicalOperator* op) {
    if (!op) {
        return 0;
    }
    size_t max_idx = 0;
    auto bump = [&](TableIndex tidx) {
        if (tidx.index > max_idx) {
            max_idx = tidx.index;
        }
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            bump(static_cast<const LogicalGet*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_DUMMY:
            bump(static_cast<const LogicalDummyScan*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_VALUES:
            bump(static_cast<const LogicalValues*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            bump(static_cast<const LogicalProjection*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            bump(agg->group_index);
            bump(agg->aggregate_index);
            break;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION:
            bump(static_cast<const LogicalSetOperation*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_WINDOW:
            bump(static_cast<const LogicalWindow*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_DELIM_GET:
            bump(static_cast<const LogicalDelimGet*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            bump(static_cast<const LogicalMaterializedCTE*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
            const auto* rec = static_cast<const LogicalRecursiveCTE*>(op);
            bump(rec->table_index);
            bump(rec->working_table_index);
            break;
        }
        case LogicalOperatorType::LOGICAL_CTE_REF: {
            const auto* ref = static_cast<const LogicalCTERef*>(op);
            bump(ref->table_index);
            bump(ref->cte_index);
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* join = static_cast<const LogicalComparisonJoin*>(op);
            if (join->has_mark_index) {
                bump(join->mark_index);
            }
            break;
        }
        default:
            break;
    }
    for (const auto& child : op->children) {
        max_idx = std::max(max_idx, FindMaxTableIndex(child.get()));
    }
    return max_idx;
}

bool ContainsDelimGet(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET) {
        return true;
    }
    for (const auto& child : op->children) {
        if (ContainsDelimGet(child.get())) {
            return true;
        }
    }
    return false;
}

void RewriteBindingsInSubtree(LogicalOperator* op,
                              const std::map<BindingKey, ColumnBinding>& map,
                              const LogicalOperator* skip_subtree = nullptr,
                              const LogicalOperator* skip_cte_output_bindings = nullptr);

void RewriteBindingsInExpr(Expression* expr, const std::map<BindingKey, ColumnBinding>& map) {
    if (!expr || map.empty()) {
        return;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* col = static_cast<BoundColumnRefExpression*>(expr);
            auto it = map.find(ToBindingKey(col->binding));
            if (it != map.end()) {
                col->binding = it->second;
            }
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<BoundFunctionExpression*>(expr);
            for (auto& child : fn->children) {
                RewriteBindingsInExpr(child.get(), map);
            }
            if (fn->filter_expr) {
                RewriteBindingsInExpr(fn->filter_expr.get(), map);
            }
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<BoundAggregateExpression*>(expr);
            for (auto& child : agg->children) {
                RewriteBindingsInExpr(child.get(), map);
            }
            if (agg->filter_expr) {
                RewriteBindingsInExpr(agg->filter_expr.get(), map);
            }
            for (auto& ok : agg->order_by) {
                RewriteBindingsInExpr(ok.expr.get(), map);
            }
            for (auto& da : agg->direct_args) {
                RewriteBindingsInExpr(da.get(), map);
            }
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conj = static_cast<BoundConjunctionExpression*>(expr);
            for (auto& child : conj->children) {
                RewriteBindingsInExpr(child.get(), map);
            }
            break;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subq = static_cast<BoundSubqueryExpression*>(expr);
            for (auto& child : subq->children) {
                RewriteBindingsInExpr(child.get(), map);
            }
            if (subq->subquery_plan) {
                RewriteBindingsInSubtree(subq->subquery_plan.get(), map);
            }
            break;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expr);
            for (auto& chk : c->case_checks) {
                RewriteBindingsInExpr(chk.when_expr.get(), map);
                RewriteBindingsInExpr(chk.then_expr.get(), map);
            }
            RewriteBindingsInExpr(c->else_expr.get(), map);
            break;
        }
        case ExpressionType::BOUND_CAST: {
            RewriteBindingsInExpr(static_cast<BoundCastExpression*>(expr)->child.get(), map);
            break;
        }
        default:
            break;
    }
}

void RewriteBindingsInSubtree(LogicalOperator* op,
                              const std::map<BindingKey, ColumnBinding>& map,
                              const LogicalOperator* skip_subtree,
                              const LogicalOperator* skip_cte_output_bindings) {
    if (!op || op == skip_subtree || map.empty()) {
        return;
    }
    auto rewrite_vec = [&](std::vector<std::unique_ptr<Expression>>& exprs) {
        for (auto& expr : exprs) {
            RewriteBindingsInExpr(expr.get(), map);
        }
    };
    auto rewrite_binding_vec = [&](std::vector<ColumnBinding>& bindings) {
        for (auto& binding : bindings) {
            auto it = map.find(ToBindingKey(binding));
            if (it != map.end()) {
                binding = it->second;
            }
        }
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            rewrite_vec(static_cast<LogicalGet*>(op)->filters);
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            rewrite_vec(static_cast<LogicalFilter*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            rewrite_vec(static_cast<LogicalProjection*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* agg = static_cast<LogicalAggregate*>(op);
            rewrite_vec(agg->groups);
            rewrite_vec(agg->expressions);
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT:
            rewrite_vec(static_cast<LogicalDistinct*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_ORDER: {
            auto* ord = static_cast<LogicalOrder*>(op);
            for (auto& node : ord->orders) {
                RewriteBindingsInExpr(node.expression.get(), map);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            RewriteBindingsInExpr(static_cast<LogicalExpandRows*>(op)->repeat_count.get(), map);
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* win = static_cast<LogicalWindow*>(op);
            rewrite_vec(win->partitions);
            for (auto& node : win->orders) {
                RewriteBindingsInExpr(node.expression.get(), map);
            }
            for (auto& wexpr : win->window_exprs) {
                rewrite_vec(wexpr.args);
                RewriteBindingsInExpr(wexpr.filter_expr.get(), map);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
            rewrite_vec(static_cast<LogicalComparisonJoin*>(op)->conditions);
            break;
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* dep = static_cast<LogicalDependentJoin*>(op);
            rewrite_vec(dep->conditions);
            rewrite_binding_vec(dep->correlated_columns);
            break;
        }
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            auto* delim = static_cast<LogicalDelimGet*>(op);
            rewrite_binding_vec(delim->correlated_columns);
            rewrite_binding_vec(delim->outer_bindings);
            break;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            if (op != skip_cte_output_bindings) {
                rewrite_binding_vec(static_cast<LogicalMaterializedCTE*>(op)->output_bindings);
            }
            break;
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
            auto* rec = static_cast<LogicalRecursiveCTE*>(op);
            rewrite_binding_vec(rec->output_bindings);
            rewrite_binding_vec(rec->recursive_output_bindings);
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* lim = static_cast<LogicalLimit*>(op);
            RewriteBindingsInExpr(lim->limit_count.get(), map);
            RewriteBindingsInExpr(lim->limit_offset.get(), map);
            break;
        }
        default:
            break;
    }
    for (auto& child : op->children) {
        RewriteBindingsInSubtree(child.get(), map, skip_subtree, skip_cte_output_bindings);
    }
}

void CollectReferencedBindingsOutside(const LogicalOperator* op,
                                      const std::set<const LogicalOperator*>& skip_nodes,
                                      std::set<BindingKey>& out);

void CollectBindingsInExpr(const Expression* expr, std::set<BindingKey>& out) {
    if (!expr) {
        return;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            out.insert(ToBindingKey(col->binding));
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            for (const auto& child : fn->children) {
                CollectBindingsInExpr(child.get(), out);
            }
            if (fn->filter_expr) {
                CollectBindingsInExpr(fn->filter_expr.get(), out);
            }
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            const auto* agg = static_cast<const BoundAggregateExpression*>(expr);
            for (const auto& child : agg->children) {
                CollectBindingsInExpr(child.get(), out);
            }
            if (agg->filter_expr) {
                CollectBindingsInExpr(agg->filter_expr.get(), out);
            }
            for (const auto& ok : agg->order_by) {
                CollectBindingsInExpr(ok.expr.get(), out);
            }
            for (const auto& da : agg->direct_args) {
                CollectBindingsInExpr(da.get(), out);
            }
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& child : conj->children) {
                CollectBindingsInExpr(child.get(), out);
            }
            break;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            const auto* subq = static_cast<const BoundSubqueryExpression*>(expr);
            for (const auto& child : subq->children) {
                CollectBindingsInExpr(child.get(), out);
            }
            if (subq->subquery_plan) {
                CollectReferencedBindingsOutside(subq->subquery_plan.get(), {}, out);
            }
            break;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                CollectBindingsInExpr(chk.when_expr.get(), out);
                CollectBindingsInExpr(chk.then_expr.get(), out);
            }
            CollectBindingsInExpr(c->else_expr.get(), out);
            break;
        }
        case ExpressionType::BOUND_CAST: {
            CollectBindingsInExpr(static_cast<const BoundCastExpression*>(expr)->child.get(), out);
            break;
        }
        default:
            break;
    }
}

void CollectReferencedBindingsOutside(const LogicalOperator* op,
                                      const std::set<const LogicalOperator*>& skip_nodes,
                                      std::set<BindingKey>& out) {
    if (!op || skip_nodes.count(op) > 0) {
        return;
    }
    auto collect_vec = [&](const std::vector<std::unique_ptr<Expression>>& exprs) {
        for (const auto& expr : exprs) {
            CollectBindingsInExpr(expr.get(), out);
        }
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            collect_vec(static_cast<const LogicalGet*>(op)->filters);
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            collect_vec(static_cast<const LogicalFilter*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            collect_vec(static_cast<const LogicalProjection*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            collect_vec(agg->groups);
            collect_vec(agg->expressions);
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT:
            collect_vec(static_cast<const LogicalDistinct*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_ORDER: {
            const auto* ord = static_cast<const LogicalOrder*>(op);
            for (const auto& node : ord->orders) {
                CollectBindingsInExpr(node.expression.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            CollectBindingsInExpr(static_cast<const LogicalExpandRows*>(op)->repeat_count.get(), out);
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto* win = static_cast<const LogicalWindow*>(op);
            collect_vec(win->partitions);
            for (const auto& node : win->orders) {
                CollectBindingsInExpr(node.expression.get(), out);
            }
            for (const auto& wexpr : win->window_exprs) {
                collect_vec(wexpr.args);
                CollectBindingsInExpr(wexpr.filter_expr.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
            collect_vec(static_cast<const LogicalComparisonJoin*>(op)->conditions);
            break;
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* dep = static_cast<const LogicalDependentJoin*>(op);
            collect_vec(dep->conditions);
            for (const auto& binding : dep->correlated_columns) {
                out.insert(ToBindingKey(binding));
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            const auto* delim = static_cast<const LogicalDelimGet*>(op);
            for (const auto& binding : delim->correlated_columns) {
                out.insert(ToBindingKey(binding));
            }
            for (const auto& binding : delim->outer_bindings) {
                out.insert(ToBindingKey(binding));
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
            const auto* cte = static_cast<const LogicalMaterializedCTE*>(op);
            for (const auto& binding : cte->output_bindings) {
                out.insert(ToBindingKey(binding));
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
            const auto* rec = static_cast<const LogicalRecursiveCTE*>(op);
            for (const auto& binding : rec->output_bindings) {
                out.insert(ToBindingKey(binding));
            }
            for (const auto& binding : rec->recursive_output_bindings) {
                out.insert(ToBindingKey(binding));
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            CollectBindingsInExpr(lim->limit_count.get(), out);
            CollectBindingsInExpr(lim->limit_offset.get(), out);
            break;
        }
        default:
            break;
    }
    for (const auto& child : op->children) {
        CollectReferencedBindingsOutside(child.get(), skip_nodes, out);
    }
}

void EnsureProjectedColumn(LogicalGet& get, ProjectionIndex col_idx) {
    for (const auto existing : get.projected_columns) {
        if (existing.index == col_idx.index) {
            return;
        }
    }
    get.projected_columns.push_back(col_idx);
}

const Expression* UnwrapCast(const Expression* expr) {
    return core::UnwrapTransparentCastExpr(expr);
}

bool ExtractSimpleEquality(const Expression* expr,
                           const BoundColumnRefExpression*& lhs,
                           const BoundColumnRefExpression*& rhs) {
    if (!expr || expr->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
    if (fn->function_name != "=" || fn->children.size() != 2) {
        return false;
    }
    const Expression* left_u = UnwrapCast(fn->children[0].get());
    const Expression* right_u = UnwrapCast(fn->children[1].get());
    if (!left_u || !right_u ||
        left_u->type != ExpressionType::BOUND_COLUMN_REF ||
        right_u->type != ExpressionType::BOUND_COLUMN_REF) {
        return false;
    }
    lhs = static_cast<const BoundColumnRefExpression*>(left_u);
    rhs = static_cast<const BoundColumnRefExpression*>(right_u);
    return true;
}

std::string CanonicalSingleGetFilterKey(const Expression* expr, size_t get_table_index, bool& ok) {
    if (!expr) {
        ok = false;
        return {};
    }
    std::stringstream ss;
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            if (col->binding.table_index.index != get_table_index) {
                ok = false;
                return {};
            }
            ss << "C:" << col->binding.column_index.index;
            break;
        }
        case ExpressionType::BOUND_CONSTANT: {
            const auto* c = static_cast<const BoundConstantExpression*>(expr);
            ss << "K:" << std::to_string(c->Hash());
            break;
        }
        case ExpressionType::BOUND_SQL_VALUE: {
            const auto* sv = static_cast<const BoundSqlValueExpression*>(expr);
            ss << "SV:" << std::to_string(sv->Hash());
            break;
        }
        case ExpressionType::BOUND_PARAM: {
            const auto* p = static_cast<const BoundParamExpression*>(expr);
            ss << "P:" << std::to_string(p->Hash());
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic) {
                ok = false;
                return {};
            }
            ss << "F:" << fn->function_name << ":" << fn->bound_fn.kernel_hash << ":"
               << fn->bound_fn.bind_data.Hash() << ":" << fn->winref << ":" << fn->return_type.ToString() << "(";
            for (size_t i = 0; i < fn->children.size(); ++i) {
                if (i > 0) ss << ",";
                ss << CanonicalSingleGetFilterKey(fn->children[i].get(), get_table_index, ok);
                if (!ok) return {};
            }
            if (fn->filter_expr) {
                ss << ";F=" << CanonicalSingleGetFilterKey(fn->filter_expr.get(), get_table_index, ok);
                if (!ok) return {};
            }
            ss << ")";
            break;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            ss << "CASE:" << c->return_type.ToString() << "(";
            for (size_t i = 0; i < c->case_checks.size(); ++i) {
                if (i > 0) ss << ",";
                ss << CanonicalSingleGetFilterKey(c->case_checks[i].when_expr.get(), get_table_index, ok);
                if (!ok) return {};
                ss << "->";
                ss << CanonicalSingleGetFilterKey(c->case_checks[i].then_expr.get(), get_table_index, ok);
                if (!ok) return {};
            }
            if (c->else_expr) {
                ss << ",E:" << CanonicalSingleGetFilterKey(c->else_expr.get(), get_table_index, ok);
                if (!ok) return {};
            }
            ss << ")";
            break;
        }
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic) {
                ok = false;
                return {};
            }
            ss << "CAST:" << cast->return_type.ToString() << ":" << cast->bound_fn.kernel_hash << "("
               << CanonicalSingleGetFilterKey(cast->child.get(), get_table_index, ok) << ")";
            if (!ok) return {};
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            ss << "B:" << static_cast<int>(conj->conjunction_kind) << "(";
            std::vector<std::string> parts;
            for (const auto& ch : conj->children) {
                parts.push_back(CanonicalSingleGetFilterKey(ch.get(), get_table_index, ok));
                if (!ok) return {};
            }
            if (conj->conjunction_kind == ConjunctionKind::AND ||
                conj->conjunction_kind == ConjunctionKind::OR) {
                std::sort(parts.begin(), parts.end());
            }
            for (size_t i = 0; i < parts.size(); ++i) {
                if (i > 0) ss << ",";
                ss << parts[i];
            }
            ss << ")";
            break;
        }
        default:
            ok = false;
            return {};
    }
    return ss.str();
}

bool SameLogicalGetFilters(const LogicalGet& a, const LogicalGet& b) {
    if (a.relid != b.relid || a.filters.size() != b.filters.size() ||
        a.tablesample.method != TableSampleMethod::NONE ||
        b.tablesample.method != TableSampleMethod::NONE) {
        return false;
    }
    std::vector<std::string> fa;
    std::vector<std::string> fb;
    for (const auto& f : a.filters) {
        bool ok = true;
        fa.push_back(CanonicalSingleGetFilterKey(f.get(), a.table_index.index, ok));
        if (!ok) return false;
    }
    for (const auto& f : b.filters) {
        bool ok = true;
        fb.push_back(CanonicalSingleGetFilterKey(f.get(), b.table_index.index, ok));
        if (!ok) return false;
    }
    std::sort(fa.begin(), fa.end());
    std::sort(fb.begin(), fb.end());
    return fa == fb;
}

// Resolve a ColumnBinding through a chain of simple pass-through LogicalProjections.
bool ResolveThroughProjection(const LogicalProjection* proj,
                              const ColumnBinding& binding,
                              ColumnBinding& resolved) {
    if (!proj || binding.table_index.index != proj->table_index.index) {
        resolved = binding;
        return true;
    }
    if (binding.column_index.index >= proj->expressions.size()) {
        return false;
    }
    const Expression* expr = UnwrapCast(proj->expressions[binding.column_index.index].get());
    if (!expr || expr->type != ExpressionType::BOUND_COLUMN_REF) {
        return false;
    }
    resolved = static_cast<const BoundColumnRefExpression*>(expr)->binding;
    return true;
}

// ============================================================================
// Pass 1: Correlated Scale-Invariant Delim-Aggregate Reuse (e.g. TPC-H Q17)
//
// Shape:
//   DelimJoin(left, right, corr=[c])
//     left  = [Proj] -> InnerJoin(T_outer, S, T_outer.k = S.k)
//     right = [Proj] -> Agg(groups=[T_inner.k or delim.0], aggs=[avg/min/max(T_inner.x)])
//                     -> [Proj] -> InnerJoin(T_inner, DelimGet(corr=[c]), T_inner.k = delim.0)
//   where T_outer and T_inner are identical LogicalGets (same relid & filters),
//   and c resolves to S.k (or T_outer.k).
//
// Because every row of T_outer with key k is multiplied by the same multiplicity
// m(k) >= 1 of matching rows in S, AVG/MIN/MAX over T_outer ⋈ S grouped by k is
// mathematically identical to AVG/MIN/MAX over T_inner ⋈ DISTINCT(k).
// Hoisting `left` into a LogicalMaterializedCTE eliminates the duplicate full
// scan of T_inner and converts the DelimJoin into a plain HashJoin!
// ============================================================================
bool TryRewriteDelimScaleInvariantAgg(std::unique_ptr<LogicalOperator>& root,
                                      std::unique_ptr<LogicalOperator>& node,
                                      size_t& next_table_index) {
    if (!node) {
        return false;
    }
    for (auto& child : node->children) {
        if (TryRewriteDelimScaleInvariantAgg(root, child, next_table_index)) {
            return true;
        }
    }

    if ((node->type != LogicalOperatorType::LOGICAL_DELIM_JOIN &&
         node->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) ||
        node->children.size() != 2 || !node->children[0] || !node->children[1]) {
        return false;
    }

    auto* delim = static_cast<LogicalDependentJoin*>(node.get());
    if (delim->correlated_columns.size() != 1) {
        return false;
    }
    if (ContainsDelimGet(delim->children[0].get())) {
        return false;
    }

    // Unwrap optional LogicalProjection on left child.
    LogicalProjection* left_proj = nullptr;
    LogicalOperator* left_body = delim->children[0].get();
    if (left_body->type == LogicalOperatorType::LOGICAL_PROJECTION && left_body->children.size() == 1) {
        left_proj = static_cast<LogicalProjection*>(left_body);
        left_body = left_proj->children[0].get();
    }
    if (!left_body || left_body->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        left_body->children.size() != 2) {
        return false;
    }
    auto* outer_join = static_cast<LogicalComparisonJoin*>(left_body);
    if (outer_join->join_type != JOIN_INNER || outer_join->conditions.size() != 1) {
        return false;
    }
    const BoundColumnRefExpression* outer_lhs = nullptr;
    const BoundColumnRefExpression* outer_rhs = nullptr;
    if (!ExtractSimpleEquality(outer_join->conditions[0].get(), outer_lhs, outer_rhs)) {
        return false;
    }

    // Resolve correlated column through optional left_proj.
    ColumnBinding corr_resolved{};
    if (!ResolveThroughProjection(left_proj, delim->correlated_columns[0], corr_resolved)) {
        return false;
    }

    // Identify outer_get (the base table being re-scanned on the right) and the other side S.
    LogicalGet* outer_get = nullptr;
    ColumnBinding outer_get_key{};
    ColumnBinding other_side_key{};
    auto check_outer_side = [&](LogicalOperator* cand, LogicalOperator* other) -> bool {
        if (!cand || cand->type != LogicalOperatorType::LOGICAL_GET) {
            return false;
        }
        auto* get = static_cast<LogicalGet*>(cand);
        std::set<size_t> other_tables;
        CollectOutputTables(other, other_tables);
        if (outer_lhs->binding.table_index.index == get->table_index.index &&
            other_tables.count(outer_rhs->binding.table_index.index) > 0) {
            outer_get = get;
            outer_get_key = outer_lhs->binding;
            other_side_key = outer_rhs->binding;
            return true;
        }
        if (outer_rhs->binding.table_index.index == get->table_index.index &&
            other_tables.count(outer_lhs->binding.table_index.index) > 0) {
            outer_get = get;
            outer_get_key = outer_rhs->binding;
            other_side_key = outer_lhs->binding;
            return true;
        }
        return false;
    };

    // Prefer the larger LogicalGet if both sides are LogicalGets; check which side matches corr_resolved.
    auto matches_corr = [&](const ColumnBinding& k1, const ColumnBinding& k2) {
        return ToBindingKey(corr_resolved) == ToBindingKey(k1) ||
               ToBindingKey(corr_resolved) == ToBindingKey(k2);
    };

    // Unwrap right child: [Projection]* -> Aggregate -> [Projection] -> InnerJoin(inner_get, delim_get).
    std::vector<const LogicalProjection*> right_projs;
    std::unique_ptr<LogicalOperator>* right_agg_slot = &delim->children[1];
    while (*right_agg_slot && (*right_agg_slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           (*right_agg_slot)->children.size() == 1) {
        right_projs.push_back(static_cast<const LogicalProjection*>(right_agg_slot->get()));
        right_agg_slot = &(*right_agg_slot)->children[0];
    }
    if (!*right_agg_slot || (*right_agg_slot)->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        (*right_agg_slot)->children.size() != 1) {
        return false;
    }
    auto* inner_agg = static_cast<LogicalAggregate*>(right_agg_slot->get());
    if (inner_agg->groups.size() != 1 || inner_agg->expressions.empty()) {
        return false;
    }
    for (const auto& agg_expr : inner_agg->expressions) {
        if (!agg_expr || agg_expr->type != ExpressionType::BOUND_AGGREGATE) {
            return false;
        }
        const auto* agg_fn = static_cast<const BoundAggregateExpression*>(agg_expr.get());
        if (agg_fn->is_distinct ||
            agg_fn->filter_expr != nullptr ||
            !agg_fn->order_by.empty() ||
            agg_fn->is_ordered_set ||
            !agg_fn->direct_args.empty() ||
            (agg_fn->function_name != "avg" &&
             agg_fn->function_name != "min" &&
             agg_fn->function_name != "max")) {
            return false;
        }
    }

    std::unique_ptr<LogicalOperator>* inner_join_slot = &inner_agg->children[0];
    LogicalProjection* inner_pre_proj = nullptr;
    if (*inner_join_slot && (*inner_join_slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        (*inner_join_slot)->children.size() == 1) {
        inner_pre_proj = static_cast<LogicalProjection*>(inner_join_slot->get());
        inner_join_slot = &inner_pre_proj->children[0];
    }
    if (!*inner_join_slot || (*inner_join_slot)->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        (*inner_join_slot)->children.size() != 2) {
        return false;
    }
    auto* inner_join = static_cast<LogicalComparisonJoin*>(inner_join_slot->get());
    if (inner_join->join_type != JOIN_INNER || inner_join->conditions.size() != 1) {
        return false;
    }

    LogicalGet* inner_get = nullptr;
    LogicalDelimGet* delim_get = nullptr;
    if (inner_join->children[0]->type == LogicalOperatorType::LOGICAL_GET &&
        inner_join->children[1]->type == LogicalOperatorType::LOGICAL_DELIM_GET) {
        inner_get = static_cast<LogicalGet*>(inner_join->children[0].get());
        delim_get = static_cast<LogicalDelimGet*>(inner_join->children[1].get());
    } else if (inner_join->children[1]->type == LogicalOperatorType::LOGICAL_GET &&
               inner_join->children[0]->type == LogicalOperatorType::LOGICAL_DELIM_GET) {
        inner_get = static_cast<LogicalGet*>(inner_join->children[1].get());
        delim_get = static_cast<LogicalDelimGet*>(inner_join->children[0].get());
    } else {
        return false;
    }
    if (delim_get->correlated_columns.size() != 1) {
        return false;
    }

    // Match outer_get against inner_get (try child 0 then child 1 of outer_join).
    bool matched_outer = false;
    if (check_outer_side(outer_join->children[0].get(), outer_join->children[1].get()) &&
        SameLogicalGetFilters(*outer_get, *inner_get) &&
        matches_corr(outer_get_key, other_side_key)) {
        matched_outer = true;
    } else if (check_outer_side(outer_join->children[1].get(), outer_join->children[0].get()) &&
               SameLogicalGetFilters(*outer_get, *inner_get) &&
               matches_corr(outer_get_key, other_side_key)) {
        matched_outer = true;
    }
    if (!matched_outer) {
        return false;
    }

    // Verify inner_join condition equates inner_get.<outer_get_key.col> = delim_get.0.
    const BoundColumnRefExpression* inner_lhs = nullptr;
    const BoundColumnRefExpression* inner_rhs = nullptr;
    if (!ExtractSimpleEquality(inner_join->conditions[0].get(), inner_lhs, inner_rhs)) {
        return false;
    }
    bool inner_cond_ok = false;
    if (inner_lhs->binding.table_index.index == inner_get->table_index.index &&
        inner_lhs->binding.column_index.index == outer_get_key.column_index.index &&
        inner_rhs->binding.table_index.index == delim_get->table_index.index &&
        inner_rhs->binding.column_index.index == 0) {
        inner_cond_ok = true;
    } else if (inner_rhs->binding.table_index.index == inner_get->table_index.index &&
               inner_rhs->binding.column_index.index == outer_get_key.column_index.index &&
               inner_lhs->binding.table_index.index == delim_get->table_index.index &&
               inner_lhs->binding.column_index.index == 0) {
        inner_cond_ok = true;
    }
    if (!inner_cond_ok) {
        return false;
    }

    // Verify inner_agg group resolves to inner_get.<outer_get_key.col> or delim_get.0.
    const Expression* grp_u = UnwrapCast(inner_agg->groups[0].get());
    if (!grp_u || grp_u->type != ExpressionType::BOUND_COLUMN_REF) {
        return false;
    }
    ColumnBinding grp_b = static_cast<const BoundColumnRefExpression*>(grp_u)->binding;
    if (!ResolveThroughProjection(inner_pre_proj, grp_b, grp_b)) {
        return false;
    }
    const bool grp_is_key =
        (grp_b.table_index.index == inner_get->table_index.index &&
         grp_b.column_index.index == outer_get_key.column_index.index) ||
        (grp_b.table_index.index == delim_get->table_index.index &&
         grp_b.column_index.index == 0);
    if (!grp_is_key) {
        return false;
    }

    // Collect all columns of inner_get referenced by inner_agg (through optional inner_pre_proj).
    std::set<BindingKey> inner_refs;
    for (const auto& g : inner_agg->groups) CollectBindingsInExpr(g.get(), inner_refs);
    for (const auto& e : inner_agg->expressions) CollectBindingsInExpr(e.get(), inner_refs);

    std::set<size_t> needed_inner_get_cols;
    needed_inner_get_cols.insert(outer_get_key.column_index.index);
    for (const auto& ref : inner_refs) {
        ColumnBinding b{TableIndex{ref.first}, ProjectionIndex{ref.second}};
        if (!ResolveThroughProjection(inner_pre_proj, b, b)) {
            return false;
        }
        if (b.table_index.index == inner_get->table_index.index) {
            needed_inner_get_cols.insert(b.column_index.index);
        } else if (b.table_index.index == delim_get->table_index.index && b.column_index.index == 0) {
            // Maps to corr_resolved / outer_get_key.
        } else {
            return false;
        }
    }

    // Ensure outer_get projects all columns needed by inner_agg.
    for (size_t col_idx : needed_inner_get_cols) {
        EnsureProjectedColumn(*outer_get, ProjectionIndex{col_idx});
    }

    // If left has a LogicalProjection, ensure each needed outer_get column is exposed by left_proj.
    std::map<size_t, ColumnBinding> inner_col_to_left_binding;
    for (size_t col_idx : needed_inner_get_cols) {
        ColumnBinding target{outer_get->table_index, ProjectionIndex{col_idx}};
        if (left_proj != nullptr) {
            bool found = false;
            for (size_t i = 0; i < left_proj->expressions.size(); ++i) {
                const Expression* e = UnwrapCast(left_proj->expressions[i].get());
                if (e && e->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* cr = static_cast<const BoundColumnRefExpression*>(e);
                    if (cr->binding.table_index.index == target.table_index.index &&
                        cr->binding.column_index.index == target.column_index.index) {
                        inner_col_to_left_binding[col_idx] = ColumnBinding{left_proj->table_index, ProjectionIndex{i}};
                        found = true;
                        break;
                    }
                }
            }
            if (!found) {
                size_t new_pos = left_proj->expressions.size();
                std::string cname = col_idx < outer_get->output_names.size()
                    ? outer_get->output_names[col_idx]
                    : "col" + std::to_string(col_idx + 1);
                const auto ctype = col_idx < outer_get->output_types.size()
                    ? outer_get->output_types[col_idx].logical_type
                    : core::LogicalType::Invalid();
                left_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                    target, outer_get->table_name, cname, ctype));
                left_proj->output_names.push_back(cname);
                inner_col_to_left_binding[col_idx] = ColumnBinding{left_proj->table_index, ProjectionIndex{new_pos}};
            }
        } else {
            inner_col_to_left_binding[col_idx] = target;
        }
    }

    // Collect all bindings produced by left that are referenced anywhere outside left (excluding right's inner_join).
    std::set<size_t> left_tables;
    CollectOutputTables(delim->children[0].get(), left_tables);
    std::set<BindingKey> ext_refs;
    CollectReferencedBindingsOutside(root.get(), {delim->children[0].get()}, ext_refs);

    std::vector<ColumnBinding> cte_output_bindings;
    std::set<BindingKey> cte_output_seen;
    auto add_cte_output = [&](const ColumnBinding& b) -> size_t {
        BindingKey k = ToBindingKey(b);
        for (size_t i = 0; i < cte_output_bindings.size(); ++i) {
            if (ToBindingKey(cte_output_bindings[i]) == k) {
                return i;
            }
        }
        size_t pos = cte_output_bindings.size();
        cte_output_bindings.push_back(b);
        cte_output_seen.insert(k);
        return pos;
    };

    for (const auto& ref : ext_refs) {
        if (left_tables.count(ref.first) > 0) {
            add_cte_output(ColumnBinding{TableIndex{ref.first}, ProjectionIndex{ref.second}});
        }
    }
    for (const auto& kv : inner_col_to_left_binding) {
        add_cte_output(kv.second);
    }
    if (cte_output_bindings.empty()) {
        return false;
    }

    const TableIndex cte_idx{++next_table_index};
    const TableIndex scan1_idx{++next_table_index};
    const TableIndex scan2_idx{++next_table_index};
    const std::string cte_name = "cte_delim_" + std::to_string(cte_idx.index);

    std::vector<std::string> cte_output_names;
    cte_output_names.reserve(cte_output_bindings.size());
    for (size_t i = 0; i < cte_output_bindings.size(); ++i) {
        cte_output_names.push_back("c" + std::to_string(i));
    }

    // Build binding rewrite maps for scan1 (outer side) and scan2 (inner agg side).
    std::map<BindingKey, ColumnBinding> scan1_map;
    for (size_t i = 0; i < cte_output_bindings.size(); ++i) {
        scan1_map[ToBindingKey(cte_output_bindings[i])] = ColumnBinding{scan1_idx, ProjectionIndex{i}};
    }

    std::map<BindingKey, ColumnBinding> scan2_map;
    for (const auto& kv : inner_col_to_left_binding) {
        size_t pos = add_cte_output(kv.second);
        scan2_map[{inner_get->table_index.index, kv.first}] = ColumnBinding{scan2_idx, ProjectionIndex{pos}};
    }
    // Map delim_get.0 to scan2's key column (prefer corr binding if in cte_output, else outer_get_key).
    size_t delim_pos = add_cte_output(inner_col_to_left_binding[outer_get_key.column_index.index]);
    scan2_map[{delim_get->table_index.index, 0}] = ColumnBinding{scan2_idx, ProjectionIndex{delim_pos}};

    const size_t producer_card = delim->children[0]->estimated_cardinality;

    auto scan1 = std::make_unique<LogicalCTERef>(scan1_idx, cte_idx, cte_name);
    scan1->output_names = cte_output_names;
    scan1->estimated_cardinality = producer_card;

    auto scan2 = std::make_unique<LogicalCTERef>(scan2_idx, cte_idx, cte_name);
    scan2->output_names = cte_output_names;
    scan2->estimated_cardinality = producer_card;

    auto cte = std::make_unique<LogicalMaterializedCTE>(cte_idx, cte_name);
    cte->output_bindings = cte_output_bindings;
    cte->output_names = cte_output_names;
    cte->estimated_cardinality = delim->estimated_cardinality;
    cte->children.push_back(std::move(delim->children[0]));

    // Replace inner_join with scan2 and rewrite bindings inside right branch.
    *inner_join_slot = std::move(scan2);
    RewriteBindingsInSubtree(delim->children[1].get(), scan2_map);

    // Replace delim with a plain LogicalComparisonJoin (no longer dependent/delim!).
    // JOIN_SINGLE may lower as INNER only when its sole condition is the exact
    // correlated group key equality (which every matched outer key satisfies);
    // extra residual conditions or mismatched predicates must preserve LEFT semantics.
    bool single_is_guaranteed_match = false;
    if (delim->join_type == JOIN_SINGLE && delim->conditions.size() == 1) {
        const BoundColumnRefExpression* cond_lhs = nullptr;
        const BoundColumnRefExpression* cond_rhs = nullptr;
        if (ExtractSimpleEquality(delim->conditions[0].get(), cond_lhs, cond_rhs)) {
            auto resolve_right_binding = [&](ColumnBinding b) -> bool {
                for (const LogicalProjection* p : right_projs) {
                    ColumnBinding next{};
                    if (!ResolveThroughProjection(p, b, next)) {
                        return false;
                    }
                    b = next;
                }
                return b.table_index.index == inner_agg->group_index.index &&
                       b.column_index.index == 0;
            };
            auto resolve_left_binding = [&](const ColumnBinding& b) -> bool {
                ColumnBinding resolved{};
                if (!ResolveThroughProjection(left_proj, b, resolved)) {
                    return false;
                }
                return ToBindingKey(resolved) == ToBindingKey(outer_get_key) ||
                       ToBindingKey(resolved) == ToBindingKey(other_side_key);
            };
            single_is_guaranteed_match =
                (resolve_left_binding(cond_lhs->binding) && resolve_right_binding(cond_rhs->binding)) ||
                (resolve_left_binding(cond_rhs->binding) && resolve_right_binding(cond_lhs->binding));
        }
    }
    const int plain_join_type =
        (delim->join_type == JOIN_SINGLE && single_is_guaranteed_match)
            ? JOIN_INNER
            : delim->join_type;
    auto plain_join = std::make_unique<LogicalComparisonJoin>(plain_join_type);
    plain_join->dependent = false;
    plain_join->mark_index = delim->mark_index;
    plain_join->has_mark_index = delim->has_mark_index;
    plain_join->invert_result = delim->invert_result;
    plain_join->estimated_cardinality = delim->estimated_cardinality;
    plain_join->conditions = std::move(delim->conditions);
    plain_join->children.push_back(std::move(scan1));
    plain_join->children.push_back(std::move(delim->children[1]));

    LogicalOperator* producer_raw = cte->children[0].get();
    LogicalOperator* cte_raw = cte.get();
    cte->children.push_back(std::move(plain_join));
    node = std::move(cte);

    // Rewrite references to left's old bindings everywhere outside the CTE producer
    // (and without rewriting this CTE's own output_bindings).
    RewriteBindingsInSubtree(root.get(), scan1_map, producer_raw, cte_raw);
    return true;
}

// ============================================================================
// Pass 2: Self-Join Filtered-Aggregate Reuse via Eager Aggregation (e.g. TPC-H Q18)
//
// Shape:
//   OuterAgg(groups=G, aggs=[SUM/MIN/MAX(B.x), ...])
//     -> [Proj] -> InnerJoin(A, B, A.k = B.k)
//   where B is LogicalGet(R, F) (no other columns of B used above the join),
//   and A contains SemiJoin(X, Y, X.k = Y.k) with X.k transitively equated to A.k,
//   and Y = [Distinct/Proj]* -> [Filter(P)] -> InnerAgg(group=[R.k], aggs=[..., SUM/MIN/MAX(R.x)])
//           -> [Proj] -> LogicalGet(R, F).
//
// Hoists `[Filter(P)] -> InnerAgg` into a LogicalMaterializedCTE shared between
// the SemiJoin's build side and the outer InnerJoin's B side, rewriting OuterAgg's
// SUM/MIN/MAX(B.x) to aggregate the pre-aggregated CTE column!
// ============================================================================
void CollectTransitiveEqualities(const LogicalOperator* op,
                                 std::vector<std::pair<BindingKey, BindingKey>>& eqs) {
    if (!op) {
        return;
    }
    if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        const auto* join = static_cast<const LogicalComparisonJoin*>(op);
        if (join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI) {
            for (const auto& cond : join->conditions) {
                const BoundColumnRefExpression* l = nullptr;
                const BoundColumnRefExpression* r = nullptr;
                if (ExtractSimpleEquality(cond.get(), l, r)) {
                    eqs.push_back({ToBindingKey(l->binding), ToBindingKey(r->binding)});
                }
            }
        }
    } else if (op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        const auto* proj = static_cast<const LogicalProjection*>(op);
        for (size_t i = 0; i < proj->expressions.size(); ++i) {
            const Expression* u = UnwrapCast(proj->expressions[i].get());
            if (u && u->type == ExpressionType::BOUND_COLUMN_REF) {
                const auto* cr = static_cast<const BoundColumnRefExpression*>(u);
                eqs.push_back({{proj->table_index.index, i}, ToBindingKey(cr->binding)});
            }
        }
    }
    for (const auto& child : op->children) {
        CollectTransitiveEqualities(child.get(), eqs);
    }
}

std::set<BindingKey> ComputeEqualityClass(const BindingKey& seed,
                                          const std::vector<std::pair<BindingKey, BindingKey>>& eqs) {
    std::set<BindingKey> cls{seed};
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto& e : eqs) {
            if (cls.count(e.first) > 0 && cls.count(e.second) == 0) {
                cls.insert(e.second);
                changed = true;
            } else if (cls.count(e.second) > 0 && cls.count(e.first) == 0) {
                cls.insert(e.first);
                changed = true;
            }
        }
    }
    return cls;
}

struct SemiAggMatch {
    std::unique_ptr<LogicalOperator>* producer_slot = nullptr;
    LogicalAggregate* inner_agg = nullptr;
    LogicalGet* inner_get = nullptr;
    std::vector<size_t> matched_inner_agg_indices;
};

bool FindMatchingSemiFilteredAgg(std::unique_ptr<LogicalOperator>& node,
                                 const std::set<BindingKey>& a_key_class,
                                 const LogicalGet& outer_get,
                                 size_t outer_key_col,
                                 const std::vector<std::pair<std::string, size_t>>& needed_aggs,
                                 SemiAggMatch& out) {
    if (!node) {
        return false;
    }
    if (node->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN && node->children.size() == 2) {
        auto* join = static_cast<LogicalComparisonJoin*>(node.get());
        if (join->join_type == JOIN_SEMI && join->conditions.size() == 1) {
            const BoundColumnRefExpression* lhs = nullptr;
            const BoundColumnRefExpression* rhs = nullptr;
            if (ExtractSimpleEquality(join->conditions[0].get(), lhs, rhs)) {
                std::set<size_t> left_tables;
                std::set<size_t> right_tables;
                CollectOutputTables(join->children[0].get(), left_tables);
                CollectOutputTables(join->children[1].get(), right_tables);

                const BoundColumnRefExpression* x_ref = nullptr;
                const BoundColumnRefExpression* y_ref = nullptr;
                if (left_tables.count(lhs->binding.table_index.index) > 0 &&
                    right_tables.count(rhs->binding.table_index.index) > 0) {
                    x_ref = lhs;
                    y_ref = rhs;
                } else if (left_tables.count(rhs->binding.table_index.index) > 0 &&
                           right_tables.count(lhs->binding.table_index.index) > 0) {
                    x_ref = rhs;
                    y_ref = lhs;
                }

                if (x_ref != nullptr && y_ref != nullptr &&
                    a_key_class.count(ToBindingKey(x_ref->binding)) > 0 &&
                    !ContainsDelimGet(join->children[1].get())) {
                    // Walk down Y through optional Distinct / Projection to Filter or Aggregate.
                    std::unique_ptr<LogicalOperator>* cursor = &join->children[1];
                    ColumnBinding y_binding = y_ref->binding;
                    bool unwrap_ok = true;
                    while (*cursor &&
                           ((*cursor)->type == LogicalOperatorType::LOGICAL_PROJECTION ||
                            (*cursor)->type == LogicalOperatorType::LOGICAL_DISTINCT) &&
                           (*cursor)->children.size() == 1) {
                        if ((*cursor)->type == LogicalOperatorType::LOGICAL_PROJECTION) {
                            auto* proj = static_cast<LogicalProjection*>(cursor->get());
                            if (!ResolveThroughProjection(proj, y_binding, y_binding)) {
                                unwrap_ok = false;
                                break;
                            }
                        }
                        cursor = &(*cursor)->children[0];
                    }

                    if (unwrap_ok && *cursor) {
                        std::unique_ptr<LogicalOperator>* producer_slot = cursor;
                        LogicalOperator* agg_cand = cursor->get();
                        if (agg_cand->type == LogicalOperatorType::LOGICAL_FILTER &&
                            agg_cand->children.size() == 1) {
                            agg_cand = agg_cand->children[0].get();
                        }
                        if (agg_cand &&
                            agg_cand->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
                            agg_cand->children.size() == 1) {
                            auto* inner_agg = static_cast<LogicalAggregate*>(agg_cand);
                            if (inner_agg->groups.size() == 1 &&
                                y_binding.table_index.index == inner_agg->group_index.index &&
                                y_binding.column_index.index == 0) {
                                LogicalProjection* inner_proj = nullptr;
                                LogicalOperator* get_cand = inner_agg->children[0].get();
                                if (get_cand && get_cand->type == LogicalOperatorType::LOGICAL_PROJECTION &&
                                    get_cand->children.size() == 1) {
                                    inner_proj = static_cast<LogicalProjection*>(get_cand);
                                    get_cand = inner_proj->children[0].get();
                                }
                                if (get_cand && get_cand->type == LogicalOperatorType::LOGICAL_GET) {
                                    auto* inner_get = static_cast<LogicalGet*>(get_cand);
                                    if (SameLogicalGetFilters(outer_get, *inner_get)) {
                                        const Expression* grp_u = UnwrapCast(inner_agg->groups[0].get());
                                        ColumnBinding grp_b{};
                                        if (grp_u && grp_u->type == ExpressionType::BOUND_COLUMN_REF &&
                                            ResolveThroughProjection(
                                                inner_proj,
                                                static_cast<const BoundColumnRefExpression*>(grp_u)->binding,
                                                grp_b) &&
                                            grp_b.table_index.index == inner_get->table_index.index &&
                                            grp_b.column_index.index == outer_key_col) {
                                            std::vector<size_t> matched_indices;
                                            bool all_aggs_found = true;
                                            for (const auto& need : needed_aggs) {
                                                bool found = false;
                                                for (size_t j = 0; j < inner_agg->expressions.size(); ++j) {
                                                    const auto* ae = dynamic_cast<const BoundAggregateExpression*>(
                                                        inner_agg->expressions[j].get());
                                                    if (!ae || ae->is_distinct ||
                                                        ae->filter_expr != nullptr ||
                                                        !ae->order_by.empty() ||
                                                        ae->is_ordered_set ||
                                                        !ae->direct_args.empty() ||
                                                        ae->function_name != need.first ||
                                                        ae->children.size() != 1) {
                                                        continue;
                                                    }
                                                    const Expression* arg_u = UnwrapCast(ae->children[0].get());
                                                    if (!arg_u || arg_u->type != ExpressionType::BOUND_COLUMN_REF) {
                                                        continue;
                                                    }
                                                    ColumnBinding arg_b{};
                                                    if (!ResolveThroughProjection(
                                                            inner_proj,
                                                            static_cast<const BoundColumnRefExpression*>(arg_u)->binding,
                                                            arg_b)) {
                                                        continue;
                                                    }
                                                    if (arg_b.table_index.index == inner_get->table_index.index &&
                                                        arg_b.column_index.index == need.second) {
                                                        matched_indices.push_back(j);
                                                        found = true;
                                                        break;
                                                    }
                                                }
                                                if (!found) {
                                                    all_aggs_found = false;
                                                    break;
                                                }
                                            }
                                            if (all_aggs_found) {
                                                out.producer_slot = producer_slot;
                                                out.inner_agg = inner_agg;
                                                out.inner_get = inner_get;
                                                out.matched_inner_agg_indices = std::move(matched_indices);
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
    for (auto& child : node->children) {
        if (FindMatchingSemiFilteredAgg(child, a_key_class, outer_get, outer_key_col, needed_aggs, out)) {
            return true;
        }
    }
    return false;
}

bool TryRewriteSelfJoinFilteredAgg(std::unique_ptr<LogicalOperator>& node, size_t& next_table_index) {
    if (!node) {
        return false;
    }
    for (auto& child : node->children) {
        if (TryRewriteSelfJoinFilteredAgg(child, next_table_index)) {
            return true;
        }
    }

    if (node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        node->children.size() != 1 || !node->children[0]) {
        return false;
    }
    auto* outer_agg = static_cast<LogicalAggregate*>(node.get());
    if (outer_agg->expressions.empty()) {
        return false;
    }

    LogicalProjection* mid_proj = nullptr;
    LogicalOperator* join_cand = outer_agg->children[0].get();
    if (join_cand->type == LogicalOperatorType::LOGICAL_PROJECTION && join_cand->children.size() == 1) {
        mid_proj = static_cast<LogicalProjection*>(join_cand);
        join_cand = mid_proj->children[0].get();
    }
    if (!join_cand || join_cand->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        join_cand->children.size() != 2) {
        return false;
    }
    auto* outer_join = static_cast<LogicalComparisonJoin*>(join_cand);
    if (outer_join->join_type != JOIN_INNER || outer_join->conditions.size() != 1) {
        return false;
    }
    const BoundColumnRefExpression* jlhs = nullptr;
    const BoundColumnRefExpression* jrhs = nullptr;
    if (!ExtractSimpleEquality(outer_join->conditions[0].get(), jlhs, jrhs)) {
        return false;
    }

    for (size_t b_side = 0; b_side < 2; ++b_side) {
        const size_t a_side = 1 - b_side;
        if (!outer_join->children[b_side] ||
            outer_join->children[b_side]->type != LogicalOperatorType::LOGICAL_GET) {
            continue;
        }
        auto* outer_get = static_cast<LogicalGet*>(outer_join->children[b_side].get());
        std::set<size_t> a_tables;
        CollectOutputTables(outer_join->children[a_side].get(), a_tables);

        ColumnBinding a_key{};
        ColumnBinding b_key{};
        if (a_tables.count(jlhs->binding.table_index.index) > 0 &&
            jrhs->binding.table_index.index == outer_get->table_index.index) {
            a_key = jlhs->binding;
            b_key = jrhs->binding;
        } else if (a_tables.count(jrhs->binding.table_index.index) > 0 &&
                   jlhs->binding.table_index.index == outer_get->table_index.index) {
            a_key = jrhs->binding;
            b_key = jlhs->binding;
        } else {
            continue;
        }

        // Verify outer_agg groups do not reference B (except optionally b_key).
        bool groups_ok = true;
        for (const auto& g : outer_agg->groups) {
            std::set<BindingKey> grefs;
            CollectBindingsInExpr(g.get(), grefs);
            for (const auto& r : grefs) {
                ColumnBinding b{TableIndex{r.first}, ProjectionIndex{r.second}};
                if (!ResolveThroughProjection(mid_proj, b, b)) {
                    groups_ok = false;
                    break;
                }
                if (b.table_index.index == outer_get->table_index.index &&
                    b.column_index.index != b_key.column_index.index) {
                    groups_ok = false;
                    break;
                }
            }
            if (!groups_ok) break;
        }
        if (!groups_ok) {
            continue;
        }

        // Verify every aggregate in outer_agg referencing B is non-distinct sum/min/max(B.col).
        std::vector<std::pair<std::string, size_t>> needed_aggs;
        std::vector<size_t> outer_agg_positions;
        bool aggs_ok = true;
        for (size_t i = 0; i < outer_agg->expressions.size(); ++i) {
            const auto* ae = dynamic_cast<const BoundAggregateExpression*>(outer_agg->expressions[i].get());
            if (!ae) {
                aggs_ok = false;
                break;
            }
            std::set<BindingKey> arefs;
            CollectBindingsInExpr(ae, arefs);
            bool touches_b = false;
            for (const auto& r : arefs) {
                ColumnBinding b{TableIndex{r.first}, ProjectionIndex{r.second}};
                if (ResolveThroughProjection(mid_proj, b, b) &&
                    b.table_index.index == outer_get->table_index.index) {
                    touches_b = true;
                    break;
                }
            }
            if (!touches_b) {
                // COUNT(*) or an aggregate on A would change multiplicity if B is pre-aggregated!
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
                 ae->function_name != "max")) {
                aggs_ok = false;
                break;
            }
            const Expression* arg_u = UnwrapCast(ae->children[0].get());
            if (!arg_u || arg_u->type != ExpressionType::BOUND_COLUMN_REF) {
                aggs_ok = false;
                break;
            }
            ColumnBinding arg_b{};
            if (!ResolveThroughProjection(
                    mid_proj,
                    static_cast<const BoundColumnRefExpression*>(arg_u)->binding,
                    arg_b) ||
                arg_b.table_index.index != outer_get->table_index.index) {
                aggs_ok = false;
                break;
            }
            needed_aggs.push_back({ae->function_name, arg_b.column_index.index});
            outer_agg_positions.push_back(i);
        }
        if (!aggs_ok || needed_aggs.empty()) {
            continue;
        }

        // Compute transitive equality class of a_key within A and find matching SemiJoin.
        std::vector<std::pair<BindingKey, BindingKey>> a_eqs;
        CollectTransitiveEqualities(outer_join->children[a_side].get(), a_eqs);
        std::set<BindingKey> a_key_class = ComputeEqualityClass(ToBindingKey(a_key), a_eqs);

        SemiAggMatch match;
        if (!FindMatchingSemiFilteredAgg(
                outer_join->children[a_side],
                a_key_class,
                *outer_get,
                b_key.column_index.index,
                needed_aggs,
                match)) {
            continue;
        }

        // Hoist *match.producer_slot into a LogicalMaterializedCTE above outer_agg!
        const TableIndex cte_idx{++next_table_index};
        const TableIndex scan1_idx{++next_table_index};
        const TableIndex scan2_idx{++next_table_index};
        const std::string cte_name = "cte_agg_reuse_" + std::to_string(cte_idx.index);

        std::vector<ColumnBinding> cte_output_bindings;
        std::vector<std::string> cte_output_names;
        cte_output_bindings.push_back(ColumnBinding{match.inner_agg->group_index, ProjectionIndex{0}});
        cte_output_names.push_back(
            !match.inner_agg->group_names.empty() ? match.inner_agg->group_names[0] : "grp0");

        // Deduplicate matched inner aggregate indices in cte_output_bindings.
        std::map<size_t, size_t> inner_agg_to_cte_pos;
        for (size_t idx : match.matched_inner_agg_indices) {
            if (inner_agg_to_cte_pos.count(idx) == 0) {
                size_t pos = cte_output_bindings.size();
                inner_agg_to_cte_pos[idx] = pos;
                cte_output_bindings.push_back(ColumnBinding{match.inner_agg->aggregate_index, ProjectionIndex{idx}});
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

        // Replace producer slot inside A with scan1 and rewrite A's bindings to scan1.
        *match.producer_slot = std::move(scan1);
        std::map<BindingKey, ColumnBinding> scan1_map;
        for (size_t i = 0; i < cte_output_bindings.size(); ++i) {
            scan1_map[ToBindingKey(cte_output_bindings[i])] = ColumnBinding{scan1_idx, ProjectionIndex{i}};
        }
        RewriteBindingsInSubtree(outer_join->children[a_side].get(), scan1_map);

        // Replace B (outer_get) with scan2 and rewrite outer_join/mid_proj/outer_agg references!
        std::map<BindingKey, ColumnBinding> scan2_map;
        scan2_map[ToBindingKey(b_key)] = ColumnBinding{scan2_idx, ProjectionIndex{0}};
        for (size_t i = 0; i < needed_aggs.size(); ++i) {
            const size_t cte_pos = inner_agg_to_cte_pos[match.matched_inner_agg_indices[i]];
            scan2_map[{outer_get->table_index.index, needed_aggs[i].second}] =
                ColumnBinding{scan2_idx, ProjectionIndex{cte_pos}};
        }

        outer_join->children[b_side] = std::move(scan2);
        for (auto& cond : outer_join->conditions) {
            RewriteBindingsInExpr(cond.get(), scan2_map);
        }
        if (mid_proj != nullptr) {
            for (auto& expr : mid_proj->expressions) {
                RewriteBindingsInExpr(expr.get(), scan2_map);
            }
        }
        for (auto& g : outer_agg->groups) {
            RewriteBindingsInExpr(g.get(), scan2_map);
        }
        for (auto& e : outer_agg->expressions) {
            RewriteBindingsInExpr(e.get(), scan2_map);
        }

        // Update cardinality estimates on outer_join / mid_proj / outer_agg so HashJoin build side picks cleanly.
        const size_t new_card = std::min(outer_join->estimated_cardinality,
                                         std::max<size_t>(1, producer_card));
        outer_join->estimated_cardinality = new_card;
        if (mid_proj != nullptr) {
            mid_proj->estimated_cardinality = new_card;
        }
        outer_agg->estimated_cardinality = std::min(outer_agg->estimated_cardinality, new_card);

        cte->children.push_back(std::move(node));
        node = std::move(cte);
        return true;
    }

    return false;
}

// ============================================================================
// Pass 3: General Common Subplan Elimination (e.g. TPC-H Q15, Q11, Q02, views/CTEs)
// ============================================================================
struct SubtreeSignature {
    bool eligible = false;
    bool has_join_or_agg = false;
    bool has_agg = false;
    size_t sum_base_scan_rows = 0;
    std::string key;
    // Canonical local table index assignment: actual_table_index -> canonical_id
    std::map<size_t, size_t> table_to_canon;
    // Reverse map: canonical_id -> actual_table_index
    std::vector<size_t> canon_to_table;
    // For each canonical_id that corresponds to a LogicalGet: pointer to that LogicalGet
    std::map<size_t, LogicalGet*> canon_to_get;
};

std::string CanonicalizeExpr(const Expression* expr,
                             const std::map<size_t, size_t>& table_to_canon,
                             bool& ok) {
    if (!expr) {
        ok = false;
        return {};
    }
    std::stringstream ss;
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            auto it = table_to_canon.find(col->binding.table_index.index);
            if (it == table_to_canon.end()) {
                ok = false;
                return {};
            }
            ss << "C:" << it->second << "." << col->binding.column_index.index;
            break;
        }
        case ExpressionType::BOUND_CONSTANT: {
            const auto* c = static_cast<const BoundConstantExpression*>(expr);
            ss << "K:" << std::to_string(c->Hash());
            break;
        }
        case ExpressionType::BOUND_SQL_VALUE: {
            const auto* sv = static_cast<const BoundSqlValueExpression*>(expr);
            ss << "SV:" << std::to_string(sv->Hash());
            break;
        }
        case ExpressionType::BOUND_PARAM: {
            const auto* p = static_cast<const BoundParamExpression*>(expr);
            ss << "P:" << std::to_string(p->Hash());
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic) {
                ok = false;
                return {};
            }
            std::vector<std::string> args;
            args.reserve(fn->children.size());
            for (const auto& ch : fn->children) {
                args.push_back(CanonicalizeExpr(ch.get(), table_to_canon, ok));
                if (!ok) return {};
            }
            if ((fn->function_name == "=" || fn->function_name == "<>" ||
                 fn->function_name == "+" || fn->function_name == "*") &&
                args.size() == 2) {
                if (args[1] < args[0]) {
                    std::swap(args[0], args[1]);
                }
            }
            ss << "F:" << fn->function_name << ":" << fn->bound_fn.kernel_hash << ":"
               << fn->bound_fn.bind_data.Hash() << ":" << fn->winref << ":" << fn->return_type.ToString() << "(";
            for (size_t i = 0; i < args.size(); ++i) {
                if (i > 0) ss << ",";
                ss << args[i];
            }
            if (fn->filter_expr) {
                ss << ";F=" << CanonicalizeExpr(fn->filter_expr.get(), table_to_canon, ok);
                if (!ok) return {};
            }
            ss << ")";
            break;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            ss << "CASE:" << c->return_type.ToString() << "(";
            for (size_t i = 0; i < c->case_checks.size(); ++i) {
                if (i > 0) ss << ",";
                ss << CanonicalizeExpr(c->case_checks[i].when_expr.get(), table_to_canon, ok);
                if (!ok) return {};
                ss << "->";
                ss << CanonicalizeExpr(c->case_checks[i].then_expr.get(), table_to_canon, ok);
                if (!ok) return {};
            }
            if (c->else_expr) {
                ss << ",E:" << CanonicalizeExpr(c->else_expr.get(), table_to_canon, ok);
                if (!ok) return {};
            }
            ss << ")";
            break;
        }
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic) {
                ok = false;
                return {};
            }
            ss << "CAST:" << cast->return_type.ToString() << ":" << cast->bound_fn.kernel_hash << "("
               << CanonicalizeExpr(cast->child.get(), table_to_canon, ok) << ")";
            if (!ok) return {};
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            const auto* agg = static_cast<const BoundAggregateExpression*>(expr);
            ss << "A:" << agg->function_name << ":" << agg->bound_agg.agg_hash << ":"
               << (agg->is_distinct ? "D" : "A")
               << (agg->is_ordered_set ? ":O" : "")
               << (agg->distinct_keep_nulls ? ":N" : "") << "(";
            for (size_t i = 0; i < agg->children.size(); ++i) {
                if (i > 0) ss << ",";
                ss << CanonicalizeExpr(agg->children[i].get(), table_to_canon, ok);
                if (!ok) return {};
            }
            if (agg->filter_expr) {
                ss << ";F=" << CanonicalizeExpr(agg->filter_expr.get(), table_to_canon, ok);
                if (!ok) return {};
            }
            for (const auto& ord : agg->order_by) {
                ss << ";OB(" << (ord.ascending ? "A" : "D") << (ord.nulls_first ? "F" : "L")
                   << "," << ord.collation_tag << ")="
                   << CanonicalizeExpr(ord.expr.get(), table_to_canon, ok);
                if (!ok) return {};
            }
            for (const auto& da : agg->direct_args) {
                ss << ";DA=" << CanonicalizeExpr(da.get(), table_to_canon, ok);
                if (!ok) return {};
            }
            ss << ")";
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            std::vector<std::string> parts;
            for (const auto& ch : conj->children) {
                parts.push_back(CanonicalizeExpr(ch.get(), table_to_canon, ok));
                if (!ok) return {};
            }
            if (conj->conjunction_kind == ConjunctionKind::AND ||
                conj->conjunction_kind == ConjunctionKind::OR) {
                std::sort(parts.begin(), parts.end());
            }
            ss << "B:" << static_cast<int>(conj->conjunction_kind) << "(";
            for (size_t i = 0; i < parts.size(); ++i) {
                if (i > 0) ss << ",";
                ss << parts[i];
            }
            ss << ")";
            break;
        }
        default:
            ok = false;
            return {};
    }
    return ss.str();
}

void AppendChildCanonTables(SubtreeSignature& parent, const SubtreeSignature& child) {
    const size_t offset = parent.canon_to_table.size();
    for (size_t i = 0; i < child.canon_to_table.size(); ++i) {
        size_t actual = child.canon_to_table[i];
        parent.table_to_canon[actual] = offset + i;
        parent.canon_to_table.push_back(actual);
    }
    for (const auto& kv : child.canon_to_get) {
        parent.canon_to_get[offset + kv.first] = kv.second;
    }
}

void ComputeSignatures(LogicalOperator* op,
                       std::map<LogicalOperator*, SubtreeSignature>& sigs) {
    if (!op) {
        return;
    }
    for (auto& child : op->children) {
        ComputeSignatures(child.get(), sigs);
    }

    SubtreeSignature sig;
    auto add_table = [&](size_t actual_tidx, LogicalGet* get_ptr = nullptr) -> size_t {
        size_t cid = sig.canon_to_table.size();
        sig.table_to_canon[actual_tidx] = cid;
        sig.canon_to_table.push_back(actual_tidx);
        if (get_ptr != nullptr) {
            sig.canon_to_get[cid] = get_ptr;
        }
        return cid;
    };

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            if (get->tablesample.method != TableSampleMethod::NONE) {
                break;
            }
            add_table(get->table_index.index, get);
            std::vector<std::string> fkeys;
            bool ok = true;
            for (const auto& f : get->filters) {
                fkeys.push_back(CanonicalizeExpr(f.get(), sig.table_to_canon, ok));
                if (!ok) break;
            }
            if (!ok) {
                break;
            }
            std::sort(fkeys.begin(), fkeys.end());
            std::stringstream ss;
            ss << "GET(" << get->relid << ";";
            for (size_t i = 0; i < fkeys.size(); ++i) {
                if (i > 0) ss << "&";
                ss << fkeys[i];
            }
            ss << ")";
            sig.eligible = true;
            sig.has_join_or_agg = false;
            sig.sum_base_scan_rows = std::max<size_t>(1, get->estimated_cardinality);
            sig.key = ss.str();
            break;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            if (op->children.size() != 1 || !op->children[0]) break;
            const auto& csig = sigs[op->children[0].get()];
            if (!csig.eligible) break;
            AppendChildCanonTables(sig, csig);
            auto* filter = static_cast<LogicalFilter*>(op);
            std::vector<std::string> pkeys;
            bool ok = true;
            for (const auto& p : filter->expressions) {
                pkeys.push_back(CanonicalizeExpr(p.get(), sig.table_to_canon, ok));
                if (!ok) break;
            }
            if (!ok) break;
            std::sort(pkeys.begin(), pkeys.end());
            std::stringstream ss;
            ss << "FILTER(" << csig.key << ";";
            for (size_t i = 0; i < pkeys.size(); ++i) {
                if (i > 0) ss << "&";
                ss << pkeys[i];
            }
            ss << ")";
            sig.eligible = true;
            sig.has_join_or_agg = csig.has_join_or_agg;
            sig.has_agg = csig.has_agg;
            sig.sum_base_scan_rows = csig.sum_base_scan_rows;
            sig.key = ss.str();
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            if (op->children.size() != 1 || !op->children[0]) break;
            const auto& csig = sigs[op->children[0].get()];
            if (!csig.eligible) break;
            AppendChildCanonTables(sig, csig);
            auto* proj = static_cast<LogicalProjection*>(op);
            std::vector<std::string> ekeys;
            bool ok = true;
            for (const auto& e : proj->expressions) {
                ekeys.push_back(CanonicalizeExpr(e.get(), sig.table_to_canon, ok));
                if (!ok) break;
            }
            if (!ok) break;
            add_table(proj->table_index.index);
            std::stringstream ss;
            ss << "PROJ(" << csig.key << ";";
            for (size_t i = 0; i < ekeys.size(); ++i) {
                if (i > 0) ss << ",";
                ss << ekeys[i];
            }
            ss << ")";
            sig.eligible = true;
            sig.has_join_or_agg = csig.has_join_or_agg;
            sig.has_agg = csig.has_agg;
            sig.sum_base_scan_rows = csig.sum_base_scan_rows;
            sig.key = ss.str();
            break;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            if (op->children.size() != 1 || !op->children[0]) break;
            const auto& csig = sigs[op->children[0].get()];
            if (!csig.eligible) break;
            AppendChildCanonTables(sig, csig);
            auto* agg = static_cast<LogicalAggregate*>(op);
            bool ok = true;
            std::vector<std::string> gkeys;
            for (const auto& g : agg->groups) {
                gkeys.push_back(CanonicalizeExpr(g.get(), sig.table_to_canon, ok));
                if (!ok) break;
            }
            std::vector<std::string> akeys;
            if (ok) {
                for (const auto& a : agg->expressions) {
                    akeys.push_back(CanonicalizeExpr(a.get(), sig.table_to_canon, ok));
                    if (!ok) break;
                }
            }
            if (!ok) break;
            add_table(agg->group_index.index);
            add_table(agg->aggregate_index.index);
            std::stringstream ss;
            ss << "AGG(" << csig.key << ";G=[";
            for (size_t i = 0; i < gkeys.size(); ++i) {
                if (i > 0) ss << ",";
                ss << gkeys[i];
            }
            ss << "];A=[";
            for (size_t i = 0; i < akeys.size(); ++i) {
                if (i > 0) ss << ",";
                ss << akeys[i];
            }
            ss << "])";
            sig.eligible = true;
            sig.has_join_or_agg = true;
            sig.has_agg = true;
            sig.sum_base_scan_rows = csig.sum_base_scan_rows;
            sig.key = ss.str();
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            if (op->children.size() != 1 || !op->children[0]) break;
            const auto& csig = sigs[op->children[0].get()];
            if (!csig.eligible) break;
            AppendChildCanonTables(sig, csig);
            auto* dist = static_cast<LogicalDistinct*>(op);
            bool ok = true;
            std::vector<std::string> dkeys;
            for (const auto& e : dist->expressions) {
                dkeys.push_back(CanonicalizeExpr(e.get(), sig.table_to_canon, ok));
                if (!ok) break;
            }
            if (!ok) break;
            std::stringstream ss;
            ss << "DIST(" << csig.key << ";";
            for (size_t i = 0; i < dkeys.size(); ++i) {
                if (i > 0) ss << ",";
                ss << dkeys[i];
            }
            ss << ")";
            sig.eligible = true;
            sig.has_join_or_agg = csig.has_join_or_agg;
            sig.has_agg = csig.has_agg;
            sig.sum_base_scan_rows = csig.sum_base_scan_rows;
            sig.key = ss.str();
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            if (op->children.size() != 2 || !op->children[0] || !op->children[1]) break;
            auto* join = static_cast<LogicalComparisonJoin*>(op);
            if (join->dependent || join->has_mark_index || join->null_keys_match) break;
            const auto& lsig = sigs[op->children[0].get()];
            const auto& rsig = sigs[op->children[1].get()];
            if (!lsig.eligible || !rsig.eligible) break;

            // For INNER join, canonicalize child order by child signature so (A ⋈ B) == (B ⋈ A).
            const bool swap_order = (join->join_type == JOIN_INNER) && (rsig.key < lsig.key);
            const auto& first_sig = swap_order ? rsig : lsig;
            const auto& second_sig = swap_order ? lsig : rsig;
            AppendChildCanonTables(sig, first_sig);
            AppendChildCanonTables(sig, second_sig);

            bool ok = true;
            std::vector<std::string> ckeys;
            for (const auto& c : join->conditions) {
                ckeys.push_back(CanonicalizeExpr(c.get(), sig.table_to_canon, ok));
                if (!ok) break;
            }
            if (!ok) break;
            std::sort(ckeys.begin(), ckeys.end());
            std::stringstream ss;
            ss << "JOIN(" << join->join_type << ";" << first_sig.key << ";" << second_sig.key << ";";
            for (size_t i = 0; i < ckeys.size(); ++i) {
                if (i > 0) ss << "&";
                ss << ckeys[i];
            }
            ss << ")";
            sig.eligible = true;
            sig.has_join_or_agg = true;
            sig.has_agg = lsig.has_agg || rsig.has_agg;
            sig.sum_base_scan_rows = lsig.sum_base_scan_rows + rsig.sum_base_scan_rows;
            sig.key = ss.str();
            break;
        }
        case LogicalOperatorType::LOGICAL_CTE_REF: {
            auto* cte_ref = static_cast<LogicalCTERef*>(op);
            add_table(cte_ref->table_index.index);
            sig.eligible = true;
            sig.has_join_or_agg = false;
            sig.sum_base_scan_rows = std::max<size_t>(1, cte_ref->estimated_cardinality);
            sig.key = "CTEREF(" + std::to_string(cte_ref->cte_index.index) + ")";
            break;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            if (op->children.size() != 2 || !op->children[0] || !op->children[1]) break;
            auto* setop = static_cast<LogicalSetOperation*>(op);
            if (setop->setop_type != SetOperationType::UNION || !setop->all) break;
            const auto& lsig = sigs[op->children[0].get()];
            const auto& rsig = sigs[op->children[1].get()];
            if (!lsig.eligible || !rsig.eligible) break;
            AppendChildCanonTables(sig, lsig);
            AppendChildCanonTables(sig, rsig);
            add_table(setop->table_index.index);
            sig.eligible = true;
            sig.has_join_or_agg = true;
            sig.has_agg = lsig.has_agg || rsig.has_agg;
            sig.sum_base_scan_rows = lsig.sum_base_scan_rows + rsig.sum_base_scan_rows;
            sig.key = "UNION_ALL(" + lsig.key + ";" + rsig.key + ")";
            break;
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
            if (op->children.size() != 2 || !op->children[0] || !op->children[1]) break;
            const auto& lsig = sigs[op->children[0].get()];
            const auto& rsig = sigs[op->children[1].get()];
            if (!lsig.eligible || !rsig.eligible) break;
            const bool swap_order = rsig.key < lsig.key;
            const auto& first_sig = swap_order ? rsig : lsig;
            const auto& second_sig = swap_order ? lsig : rsig;
            AppendChildCanonTables(sig, first_sig);
            AppendChildCanonTables(sig, second_sig);
            sig.eligible = true;
            sig.has_join_or_agg = true;
            sig.has_agg = lsig.has_agg || rsig.has_agg;
            sig.sum_base_scan_rows = lsig.sum_base_scan_rows + rsig.sum_base_scan_rows;
            sig.key = "CROSS(" + first_sig.key + ";" + second_sig.key + ")";
            break;
        }
        default:
            break;
    }

    sigs[op] = std::move(sig);
}

bool IsAncestorOf(const LogicalOperator* anc, const LogicalOperator* target) {
    if (!anc) return false;
    if (anc == target) return true;
    for (const auto& ch : anc->children) {
        if (IsAncestorOf(ch.get(), target)) return true;
    }
    return false;
}

std::unique_ptr<LogicalOperator>* FindSlotForPointer(std::unique_ptr<LogicalOperator>& cur,
                                                     const LogicalOperator* target) {
    if (cur.get() == target) {
        return &cur;
    }
    if (!cur) {
        return nullptr;
    }
    for (auto& ch : cur->children) {
        if (auto* found = FindSlotForPointer(ch, target)) {
            return found;
        }
    }
    return nullptr;
}

// Find the lowest common ancestor slot containing all target pointers.
std::unique_ptr<LogicalOperator>* FindLCASlot(std::unique_ptr<LogicalOperator>& cur,
                                              const std::vector<LogicalOperator*>& targets) {
    if (!cur) return nullptr;
    for (auto* t : targets) {
        if (!IsAncestorOf(cur.get(), t)) {
            return nullptr;
        }
    }
    for (auto& ch : cur->children) {
        if (auto* deeper = FindLCASlot(ch, targets)) {
            return deeper;
        }
    }
    return &cur;
}

bool RunOneCseRound(std::unique_ptr<LogicalOperator>& root, size_t& next_table_index) {
    std::map<LogicalOperator*, SubtreeSignature> sigs;
    ComputeSignatures(root.get(), sigs);

    // Group eligible nodes with join or agg by canonical key.
    std::map<std::string, std::vector<LogicalOperator*>> groups;
    for (auto& kv : sigs) {
        LogicalOperator* op = kv.first;
        const SubtreeSignature& sig = kv.second;
        if (!sig.eligible || !sig.has_join_or_agg) {
            continue;
        }
        // Guard against materializing a huge blowing-up join.
        if (op->estimated_cardinality > 2 * std::max<size_t>(1, sig.sum_base_scan_rows)) {
            continue;
        }
        groups[sig.key].push_back(op);
    }

    // Filter to groups with >= 2 non-overlapping occurrences, pick highest savings.
    std::string best_key;
    std::vector<LogicalOperator*> best_nodes;
    size_t best_score = 0;

    for (auto& kv : groups) {
        auto& nodes = kv.second;
        if (nodes.size() < 2) {
            continue;
        }
        // Remove any node that is a descendant of another node in the same group.
        std::vector<LogicalOperator*> disjoint;
        for (auto* n : nodes) {
            bool inside_another = false;
            for (auto* m : nodes) {
                if (m != n && IsAncestorOf(m, n)) {
                    inside_another = true;
                    break;
                }
            }
            if (!inside_another) {
                disjoint.push_back(n);
            }
        }
        if (disjoint.size() < 2) {
            continue;
        }
        const auto& sig = sigs[disjoint[0]];
        // Cost guard for join-only CSE subplans (no aggregate reduction):
        // Avoid materializing multi-hundred-MB wide join spools (e.g. TPC-H Q02
        // at SF100 where partsupp ⋈ supplier ⋈ nation ⋈ region is ~16M wide rows
        // with 5 text columns, which spills several GB and blocks downstream
        // selective Bloom filters from pushing into partsupp). Narrow/selective
        // join subplans (e.g. TPC-H Q11, ~3.2M x 3 numeric cols) stay well
        // below the 256 MB threshold.
        if (!sig.has_agg) {
            std::set<const LogicalOperator*> skip_cand(disjoint.begin(), disjoint.end());
            std::set<BindingKey> cand_ext_refs;
            CollectReferencedBindingsOutside(root.get(), skip_cand, cand_ext_refs);
            std::set<std::pair<size_t, size_t>> cand_outputs;
            for (auto* occ : disjoint) {
                const auto& osig = sigs[occ];
                for (const auto& ref : cand_ext_refs) {
                    auto it = osig.table_to_canon.find(ref.first);
                    if (it != osig.table_to_canon.end()) {
                        cand_outputs.insert({it->second, ref.second});
                    }
                }
            }
            uint64_t est_row_bytes = 16;
            for (const auto& co : cand_outputs) {
                uint64_t col_bytes = 8;
                auto git = sig.canon_to_get.find(co.first);
                if (git != sig.canon_to_get.end() && git->second != nullptr &&
                    co.second < git->second->output_types.size()) {
                    const auto ltype = git->second->output_types[co.second].logical_type;
                    if (ltype.IsStringLike() || ltype.physical_type == core::PhysicalType::VAR_BYTES) {
                        col_bytes = 64;
                    }
                }
                est_row_bytes += col_bytes;
            }
            const uint64_t est_mat_bytes =
                static_cast<uint64_t>(disjoint[0]->estimated_cardinality) * est_row_bytes;
            static constexpr uint64_t kMaxJoinOnlyCseMaterializeBytes = 32ULL * 1024ULL * 1024ULL;
            if (est_mat_bytes > kMaxJoinOnlyCseMaterializeBytes ||
                disjoint[0]->estimated_cardinality > 1000000ULL ||
                (sig.sum_base_scan_rows > 10000000ULL && disjoint[0]->estimated_cardinality > 100000ULL)) {
                continue;
            }
        }
        // Prefer maximal subtrees (higher sum_base_scan_rows, then longer signature key).
        const size_t score = sig.sum_base_scan_rows * (disjoint.size() - 1) * 1000 + sig.key.size();
        if (score > best_score) {
            best_score = score;
            best_key = kv.first;
            best_nodes = std::move(disjoint);
        }
    }

    if (best_nodes.size() < 2) {
        return false;
    }

    // Check LCA: never hoist strictly inside a LOGICAL_MATERIALIZED_CTE's producer/consumer boundary oddly.
    auto* lca_slot = FindLCASlot(root, best_nodes);
    if (!lca_slot || !*lca_slot) {
        return false;
    }
    // Verify no occurrence IS the LCA itself.
    for (auto* n : best_nodes) {
        if (n == lca_slot->get()) {
            return false;
        }
    }

    // Collect all externally referenced bindings for each occurrence, mapped to canonical (canon_tid, col_idx).
    std::set<const LogicalOperator*> skip_all(best_nodes.begin(), best_nodes.end());
    std::set<BindingKey> ext_refs;
    CollectReferencedBindingsOutside(root.get(), skip_all, ext_refs);

    std::vector<std::pair<size_t, size_t>> canonical_outputs;  // (canon_tid, col_idx)
    std::set<std::pair<size_t, size_t>> canonical_seen;
    for (auto* occ : best_nodes) {
        const auto& sig = sigs[occ];
        for (const auto& ref : ext_refs) {
            auto it = sig.table_to_canon.find(ref.first);
            if (it != sig.table_to_canon.end()) {
                std::pair<size_t, size_t> ckey{it->second, ref.second};
                if (canonical_seen.insert(ckey).second) {
                    canonical_outputs.push_back(ckey);
                }
            }
        }
    }
    if (canonical_outputs.empty()) {
        return false;
    }

    // Choose best_nodes[0] as the producer and union projected_columns from all other copies' LogicalGets.
    LogicalOperator* producer_node = best_nodes[0];
    const auto& prod_sig = sigs[producer_node];
    for (size_t k = 1; k < best_nodes.size(); ++k) {
        const auto& other_sig = sigs[best_nodes[k]];
        for (const auto& kv : other_sig.canon_to_get) {
            auto pit = prod_sig.canon_to_get.find(kv.first);
            if (pit != prod_sig.canon_to_get.end() && pit->second != nullptr && kv.second != nullptr) {
                for (const auto proj_col : kv.second->projected_columns) {
                    EnsureProjectedColumn(*pit->second, proj_col);
                }
            }
        }
    }
    // Also ensure any canonical output coming from a LogicalGet is projected in producer_node.
    for (const auto& co : canonical_outputs) {
        auto pit = prod_sig.canon_to_get.find(co.first);
        if (pit != prod_sig.canon_to_get.end() && pit->second != nullptr) {
            EnsureProjectedColumn(*pit->second, ProjectionIndex{co.second});
        }
    }

    const TableIndex cte_idx{++next_table_index};
    const std::string cte_name = "cte_cse_" + std::to_string(cte_idx.index);

    std::vector<ColumnBinding> cte_output_bindings;
    std::vector<std::string> cte_output_names;
    cte_output_bindings.reserve(canonical_outputs.size());
    cte_output_names.reserve(canonical_outputs.size());
    for (size_t i = 0; i < canonical_outputs.size(); ++i) {
        const size_t actual_tidx = prod_sig.canon_to_table[canonical_outputs[i].first];
        cte_output_bindings.push_back(ColumnBinding{TableIndex{actual_tidx}, ProjectionIndex{canonical_outputs[i].second}});
        cte_output_names.push_back("c" + std::to_string(i));
    }

    const size_t producer_card = producer_node->estimated_cardinality;

    // Locate all slots BEFORE mutating any pointer in the tree.
    std::vector<std::unique_ptr<LogicalOperator>*> occ_slots;
    occ_slots.reserve(best_nodes.size());
    for (auto* occ : best_nodes) {
        auto* slot = FindSlotForPointer(*lca_slot, occ);
        if (!slot) {
            return false;
        }
        occ_slots.push_back(slot);
    }

    // Extract producer from occ_slots[0].
    std::unique_ptr<LogicalOperator> producer_owned = std::move(*occ_slots[0]);

    // Build rewrite map across all occurrences and replace each slot with a distinct LogicalCTERef.
    std::map<BindingKey, ColumnBinding> combined_rewrite_map;
    for (size_t k = 0; k < best_nodes.size(); ++k) {
        const TableIndex scan_idx{++next_table_index};
        const auto& occ_sig = sigs[best_nodes[k]];
        for (size_t pos = 0; pos < canonical_outputs.size(); ++pos) {
            const size_t actual_tidx = occ_sig.canon_to_table[canonical_outputs[pos].first];
            combined_rewrite_map[{actual_tidx, canonical_outputs[pos].second}] =
                ColumnBinding{scan_idx, ProjectionIndex{pos}};
        }
        auto scan = std::make_unique<LogicalCTERef>(scan_idx, cte_idx, cte_name);
        scan->output_names = cte_output_names;
        scan->estimated_cardinality = producer_card;
        *occ_slots[k] = std::move(scan);
    }

    auto cte = std::make_unique<LogicalMaterializedCTE>(cte_idx, cte_name);
    cte->output_bindings = std::move(cte_output_bindings);
    cte->output_names = std::move(cte_output_names);
    cte->estimated_cardinality = (*lca_slot)->estimated_cardinality;
    LogicalOperator* producer_raw = producer_owned.get();
    LogicalOperator* cte_raw = cte.get();
    cte->children.push_back(std::move(producer_owned));
    cte->children.push_back(std::move(*lca_slot));
    *lca_slot = std::move(cte);

    // Rewrite references to all replaced subtrees everywhere outside the CTE producer
    // (and without rewriting this CTE's own output_bindings).
    RewriteBindingsInSubtree(root.get(), combined_rewrite_map, producer_raw, cte_raw);
    return true;
}

// ============================================================================
// Pass 0: Uncorrelated Single-Table Scalar Aggregate Fusion (e.g. TPC-DS Q09)
//
// Fuses K >= 2 uncorrelated scalar aggregate subqueries over the same base
// relation R along a contiguous JOIN_SINGLE or CROSS_PRODUCT spine into a
// single scan of R + a single ungrouped LogicalAggregate using per-aggregate
// FILTER (WHERE ...) clauses, intersecting common scan conjuncts and pushing
// the bounded disjunction OR(R_1, ..., R_K) down to the table scan.
// ============================================================================
bool IsFusionSafeNonThrowingExpr(const Expression* expr) noexcept {
    return core::IsGuaranteedNonThrowingExpr(
        expr, /*allow_window_ref=*/false, /*allow_single_table_i16_sum_i64=*/false);
}

bool IsFusionSafeAggregateExpr(const BoundAggregateExpression* agg) noexcept {
    return core::IsFusionSafeAggregateExpr(agg);
}

std::unique_ptr<Expression> SubstituteBindingsWithExprMap(
    const Expression* expr,
    const std::map<BindingKey, const Expression*>& subst_map,
    bool& ok) {
    if (!expr) {
        return nullptr;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            auto it = subst_map.find(ToBindingKey(col->binding));
            if (it == subst_map.end()) {
                return col->Clone();
            }
            if (!it->second) {
                ok = false;
                return nullptr;
            }
            return it->second->Copy();
        }
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_PARAM:
        case ExpressionType::BOUND_SQL_VALUE:
            return expr->Copy();
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->winref != 0) {
                ok = false;
                return nullptr;
            }
            auto clone = fn->CloneHeader();
            clone->children.reserve(fn->children.size());
            for (const auto& ch : fn->children) {
                clone->children.push_back(SubstituteBindingsWithExprMap(ch.get(), subst_map, ok));
                if (!ok) return nullptr;
            }
            if (fn->filter_expr) {
                clone->filter_expr = SubstituteBindingsWithExprMap(fn->filter_expr.get(), subst_map, ok);
                if (!ok) return nullptr;
            }
            return clone;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            const auto* agg = static_cast<const BoundAggregateExpression*>(expr);
            auto clone = agg->CloneHeader();
            clone->children.reserve(agg->children.size());
            for (const auto& ch : agg->children) {
                clone->children.push_back(SubstituteBindingsWithExprMap(ch.get(), subst_map, ok));
                if (!ok) return nullptr;
            }
            if (agg->filter_expr) {
                clone->filter_expr = SubstituteBindingsWithExprMap(agg->filter_expr.get(), subst_map, ok);
                if (!ok) return nullptr;
            }
            for (const auto& ord : agg->order_by) {
                clone->order_by.push_back(AggregateOrderKey{
                    SubstituteBindingsWithExprMap(ord.expr.get(), subst_map, ok),
                    ord.ascending,
                    ord.nulls_first,
                    ord.collation_tag});
                if (!ok) return nullptr;
            }
            for (const auto& da : agg->direct_args) {
                clone->direct_args.push_back(SubstituteBindingsWithExprMap(da.get(), subst_map, ok));
                if (!ok) return nullptr;
            }
            return clone;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            auto clone = std::make_unique<BoundConjunctionExpression>(conj->conjunction_kind);
            clone->return_type = conj->return_type;
            clone->children.reserve(conj->children.size());
            for (const auto& ch : conj->children) {
                clone->children.push_back(SubstituteBindingsWithExprMap(ch.get(), subst_map, ok));
                if (!ok) return nullptr;
            }
            return clone;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            auto clone = std::make_unique<BoundCaseExpression>(c->return_type);
            clone->case_checks.reserve(c->case_checks.size());
            for (const auto& chk : c->case_checks) {
                CaseCheck cc;
                cc.when_expr = SubstituteBindingsWithExprMap(chk.when_expr.get(), subst_map, ok);
                if (!ok) return nullptr;
                cc.then_expr = SubstituteBindingsWithExprMap(chk.then_expr.get(), subst_map, ok);
                if (!ok) return nullptr;
                clone->case_checks.push_back(std::move(cc));
            }
            if (c->else_expr) {
                clone->else_expr = SubstituteBindingsWithExprMap(c->else_expr.get(), subst_map, ok);
                if (!ok) return nullptr;
            }
            return clone;
        }
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            auto inner = SubstituteBindingsWithExprMap(cast->child.get(), subst_map, ok);
            if (!ok) return nullptr;
            return std::make_unique<BoundCastExpression>(
                std::move(inner), cast->return_type, cast->bound_fn, cast->try_cast);
        }
        default:
            ok = false;
            return nullptr;
    }
}

bool ExprOnlyReferencesSingleTablePlain(const Expression* expr,
                                        size_t allowed_table_idx,
                                        size_t max_col_bound) noexcept {
    if (!expr) {
        return true;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            return col->binding.table_index.index == allowed_table_idx &&
                   col->binding.column_index.index < max_col_bound;
        }
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_PARAM:
        case ExpressionType::BOUND_SQL_VALUE:
            return true;
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->winref != 0) {
                return false;
            }
            for (const auto& ch : fn->children) {
                if (!ExprOnlyReferencesSingleTablePlain(ch.get(), allowed_table_idx, max_col_bound)) {
                    return false;
                }
            }
            return ExprOnlyReferencesSingleTablePlain(fn->filter_expr.get(), allowed_table_idx, max_col_bound);
        }
        case ExpressionType::BOUND_CONJUNCTION:
            for (const auto& ch : static_cast<const BoundConjunctionExpression*>(expr)->children) {
                if (!ExprOnlyReferencesSingleTablePlain(ch.get(), allowed_table_idx, max_col_bound)) {
                    return false;
                }
            }
            return true;
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!ExprOnlyReferencesSingleTablePlain(chk.when_expr.get(), allowed_table_idx, max_col_bound) ||
                    !ExprOnlyReferencesSingleTablePlain(chk.then_expr.get(), allowed_table_idx, max_col_bound)) {
                    return false;
                }
            }
            return ExprOnlyReferencesSingleTablePlain(c->else_expr.get(), allowed_table_idx, max_col_bound);
        }
        case ExpressionType::BOUND_CAST:
            return ExprOnlyReferencesSingleTablePlain(
                static_cast<const BoundCastExpression*>(expr)->child.get(),
                allowed_table_idx,
                max_col_bound);
        default:
            return false;
    }
}

void FlattenAndConjuncts(std::unique_ptr<Expression> expr,
                         std::vector<std::unique_ptr<Expression>>& out) {
    if (!expr) {
        return;
    }
    if (expr->type == ExpressionType::BOUND_CONJUNCTION &&
        static_cast<BoundConjunctionExpression*>(expr.get())->conjunction_kind == ConjunctionKind::AND) {
        auto* conj = static_cast<BoundConjunctionExpression*>(expr.get());
        for (auto& ch : conj->children) {
            FlattenAndConjuncts(std::move(ch), out);
        }
        return;
    }
    out.push_back(std::move(expr));
}

std::unique_ptr<Expression> CombineConjunctsAnd(std::vector<std::unique_ptr<Expression>> parts) {
    if (parts.empty()) {
        return nullptr;
    }
    if (parts.size() == 1) {
        return std::move(parts[0]);
    }
    auto conj = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
    conj->return_type = core::LogicalType::Boolean();
    conj->children = std::move(parts);
    return conj;
}

struct FuseableScalarAggBranch {
    size_t branch_pos = 0;
    LogicalOperator* root_op = nullptr;
    const LogicalGet* orig_get = nullptr;
    const LogicalAggregate* orig_agg = nullptr;
    std::vector<std::unique_ptr<BoundAggregateExpression>> inlined_aggs;
    std::vector<std::string> agg_names;
    std::vector<std::unique_ptr<Expression>> filter_conjuncts;
    // Maps any output binding produced by orig_agg or any top LogicalProjection
    // in this branch to an expression solely over orig_agg->aggregate_index.
    std::map<BindingKey, std::unique_ptr<Expression>> output_binding_exprs;
};

bool TryExtractFuseableScalarAggBranch(LogicalOperator* branch_root,
                                       size_t branch_pos,
                                       FuseableScalarAggBranch& out) {
    if (!branch_root) {
        return false;
    }
    std::vector<const LogicalProjection*> top_projs;
    const LogicalOperator* cur = branch_root;
    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION && cur->children.size() == 1) {
        top_projs.push_back(static_cast<const LogicalProjection*>(cur));
        cur = cur->children[0].get();
    }
    if (!cur || cur->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        cur->children.size() != 1 || !cur->children[0]) {
        return false;
    }
    const auto* agg = static_cast<const LogicalAggregate*>(cur);
    if (!agg->groups.empty() || agg->expressions.empty()) {
        return false;
    }

    std::vector<const LogicalOperator*> below_ops;
    const LogicalOperator* scan_cur = agg->children[0].get();
    while (scan_cur &&
           (scan_cur->type == LogicalOperatorType::LOGICAL_PROJECTION ||
            scan_cur->type == LogicalOperatorType::LOGICAL_FILTER) &&
           scan_cur->children.size() == 1 && scan_cur->children[0]) {
        below_ops.push_back(scan_cur);
        scan_cur = scan_cur->children[0].get();
    }
    if (!scan_cur || scan_cur->type != LogicalOperatorType::LOGICAL_GET) {
        return false;
    }
    const auto* get = static_cast<const LogicalGet*>(scan_cur);
    if (get->relid == 0 || get->tablesample.method != TableSampleMethod::NONE ||
        get->output_types.empty()) {
        return false;
    }

    std::vector<std::unique_ptr<Expression>> working_aggs;
    working_aggs.reserve(agg->expressions.size());
    std::vector<std::string> agg_names;
    agg_names.reserve(agg->expressions.size());
    for (size_t i = 0; i < agg->expressions.size(); ++i) {
        if (!agg->expressions[i] || agg->expressions[i]->type != ExpressionType::BOUND_AGGREGATE) {
            return false;
        }
        working_aggs.push_back(agg->expressions[i]->Copy());
        agg_names.push_back(i < agg->aggregate_names.size()
                                ? agg->aggregate_names[i]
                                : "agg" + std::to_string(i));
    }

    std::vector<std::unique_ptr<Expression>> raw_filters;
    for (const LogicalOperator* bop : below_ops) {
        if (bop->type == LogicalOperatorType::LOGICAL_FILTER) {
            const auto* flt = static_cast<const LogicalFilter*>(bop);
            for (const auto& fe : flt->expressions) {
                if (!fe) return false;
                raw_filters.push_back(fe->Copy());
            }
        } else {
            const auto* proj = static_cast<const LogicalProjection*>(bop);
            std::map<BindingKey, const Expression*> subst;
            for (size_t c = 0; c < proj->expressions.size(); ++c) {
                subst[{proj->table_index.index, c}] = proj->expressions[c].get();
            }
            bool ok = true;
            for (auto& ae : working_aggs) {
                ae = SubstituteBindingsWithExprMap(ae.get(), subst, ok);
                if (!ok || !ae) return false;
            }
            for (auto& fe : raw_filters) {
                fe = SubstituteBindingsWithExprMap(fe.get(), subst, ok);
                if (!ok || !fe) return false;
            }
        }
    }
    for (const auto& gf : get->filters) {
        if (!gf) return false;
        raw_filters.push_back(gf->Copy());
    }

    std::vector<std::unique_ptr<Expression>> conjuncts;
    for (auto& rf : raw_filters) {
        FlattenAndConjuncts(std::move(rf), conjuncts);
    }

    const size_t get_tidx = get->table_index.index;
    const size_t get_ncols = get->output_types.size();
    for (const auto& ce : conjuncts) {
        if (!ce ||
            !ExprOnlyReferencesSingleTablePlain(ce.get(), get_tidx, get_ncols) ||
            !IsFusionSafeNonThrowingExpr(ce.get())) {
            return false;
        }
    }

    std::vector<std::unique_ptr<BoundAggregateExpression>> final_aggs;
    final_aggs.reserve(working_aggs.size());
    for (auto& ae : working_aggs) {
        if (!ae || ae->type != ExpressionType::BOUND_AGGREGATE) {
            return false;
        }
        auto* ba = static_cast<BoundAggregateExpression*>(ae.get());
        if (!IsFusionSafeAggregateExpr(ba)) {
            return false;
        }
        for (const auto& ch : ba->children) {
            if (!ExprOnlyReferencesSingleTablePlain(ch.get(), get_tidx, get_ncols)) {
                return false;
            }
        }
        if (ba->filter_expr &&
            !ExprOnlyReferencesSingleTablePlain(ba->filter_expr.get(), get_tidx, get_ncols)) {
            return false;
        }
        ae.release();
        final_aggs.emplace_back(ba);
    }

    std::map<BindingKey, std::unique_ptr<Expression>> output_exprs;
    for (size_t j = 0; j < final_aggs.size(); ++j) {
        output_exprs[{agg->aggregate_index.index, j}] = std::make_unique<BoundColumnRefExpression>(
            ColumnBinding{agg->aggregate_index, ProjectionIndex{j}},
            "agg",
            agg_names[j],
            final_aggs[j]->return_type);
    }
    for (auto it = top_projs.rbegin(); it != top_projs.rend(); ++it) {
        const LogicalProjection* tp = *it;
        std::map<BindingKey, const Expression*> subst;
        for (const auto& kv : output_exprs) {
            subst[kv.first] = kv.second.get();
        }
        for (size_t c = 0; c < tp->expressions.size(); ++c) {
            if (!tp->expressions[c]) return false;
            bool ok = true;
            auto folded = SubstituteBindingsWithExprMap(tp->expressions[c].get(), subst, ok);
            if (!ok || !folded ||
                !ExprOnlyReferencesSingleTablePlain(folded.get(), agg->aggregate_index.index, final_aggs.size())) {
                return false;
            }
            output_exprs[{tp->table_index.index, c}] = std::move(folded);
        }
    }

    out.branch_pos = branch_pos;
    out.root_op = branch_root;
    out.orig_get = get;
    out.orig_agg = agg;
    out.inlined_aggs = std::move(final_aggs);
    out.agg_names = std::move(agg_names);
    out.filter_conjuncts = std::move(conjuncts);
    out.output_binding_exprs = std::move(output_exprs);
    return true;
}

struct FusedRelationKey {
    unsigned int relid = 0;
    bool is_partitioned = false;
    size_t num_cols = 0;
    std::vector<unsigned int> partition_relids;

    bool operator<(const FusedRelationKey& o) const {
        if (relid != o.relid) return relid < o.relid;
        if (is_partitioned != o.is_partitioned) return is_partitioned < o.is_partitioned;
        if (num_cols != o.num_cols) return num_cols < o.num_cols;
        return partition_relids < o.partition_relids;
    }
};

FusedRelationKey MakeFusedRelationKey(const LogicalGet& get) {
    FusedRelationKey k;
    k.relid = get.relid;
    k.is_partitioned = get.is_partitioned;
    k.num_cols = get.output_types.size();
    if (get.is_partitioned) {
        k.partition_relids.reserve(get.partitions.size());
        for (const auto& p : get.partitions) {
            k.partition_relids.push_back(p.relid);
        }
    }
    return k;
}

bool IsConstOrParamWithoutColumns(const Expression* expr) noexcept {
    if (!expr) return false;
    if (expr->type == ExpressionType::BOUND_CONSTANT ||
        expr->type == ExpressionType::BOUND_PARAM ||
        expr->type == ExpressionType::BOUND_SQL_VALUE) {
        return true;
    }
    if (expr->type == ExpressionType::BOUND_CAST) {
        return IsConstOrParamWithoutColumns(static_cast<const BoundCastExpression*>(expr)->child.get());
    }
    return false;
}

bool TryExtractSingleColEqColIdx(const Expression* expr, size_t table_index, size_t& out_col_idx) noexcept {
    if (!expr || expr->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
    if (fn->function_name != "=" || fn->winref != 0 || fn->filter_expr != nullptr ||
        fn->children.size() != 2 || !fn->children[0] || !fn->children[1]) {
        return false;
    }
    auto check_pair = [&](const Expression* lhs, const Expression* rhs) -> bool {
        if (lhs->type != ExpressionType::BOUND_COLUMN_REF || !IsConstOrParamWithoutColumns(rhs)) {
            return false;
        }
        const auto* col = static_cast<const BoundColumnRefExpression*>(lhs);
        if (col->binding.table_index.index != table_index) {
            return false;
        }
        out_col_idx = col->binding.column_index.index;
        return true;
    };
    return check_pair(fn->children[0].get(), fn->children[1].get()) ||
           check_pair(fn->children[1].get(), fn->children[0].get());
}

std::vector<std::vector<FuseableScalarAggBranch*>> PartitionScalarAggGroupIntoChunks(
    const std::vector<FuseableScalarAggBranch*>& group) {
    if (group.size() <= 2) {
        return {group};
    }

    static constexpr size_t kMaxGeneralFusedDisjuncts = 16;
    static constexpr size_t kMaxSameColEqFusedDisjuncts = 64;

    std::vector<std::vector<std::pair<std::string, const Expression*>>> branch_ckeys(group.size());
    for (size_t b = 0; b < group.size(); ++b) {
        const auto* br = group[b];
        if (br->filter_conjuncts.empty()) {
            // An unfiltered branch already scans the entire relation; fusing every
            // branch into that single scan avoids any extra scan without losing pruning.
            return {group};
        }
        const size_t tidx = br->orig_get->table_index.index;
        std::set<std::string> seen;
        for (const auto& ce : br->filter_conjuncts) {
            bool ok = true;
            std::string ckey = CanonicalSingleGetFilterKey(ce.get(), tidx, ok);
            if (!ok) {
                return {group};
            }
            if (seen.insert(ckey).second) {
                branch_ckeys[b].push_back({std::move(ckey), ce.get()});
            }
        }
        std::sort(branch_ckeys[b].begin(), branch_ckeys[b].end(),
                  [](const auto& a, const auto& c) { return a.first < c.first; });
    }

    // Intersect common conjunct keys across the group.
    std::set<std::string> common_keys;
    for (const auto& kv : branch_ckeys[0]) {
        bool in_all = true;
        for (size_t b = 1; b < group.size(); ++b) {
            bool found = false;
            for (const auto& okv : branch_ckeys[b]) {
                if (okv.first == kv.first) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                in_all = false;
                break;
            }
        }
        if (in_all) {
            common_keys.insert(kv.first);
        }
    }

    // Check if every branch has a non-empty residual and all residuals are
    // single-column equalities on the exact same column (compiles to IN_LIST / kInConstSet).
    bool all_same_col_eq = true;
    bool have_eq_col = false;
    size_t eq_col_idx = 0;
    for (size_t b = 0; b < group.size(); ++b) {
        const size_t tidx = group[b]->orig_get->table_index.index;
        const Expression* sole_rem = nullptr;
        size_t rem_cnt = 0;
        for (const auto& kv : branch_ckeys[b]) {
            if (common_keys.count(kv.first) == 0) {
                sole_rem = kv.second;
                ++rem_cnt;
            }
        }
        if (rem_cnt == 0) {
            // This branch's filter equals the group's common prefix, so every row matching
            // common_keys is needed regardless -> fuse all branches into one scan.
            return {group};
        }
        size_t cidx = 0;
        if (rem_cnt != 1 || !TryExtractSingleColEqColIdx(sole_rem, tidx, cidx)) {
            all_same_col_eq = false;
        } else if (!have_eq_col) {
            have_eq_col = true;
            eq_col_idx = cidx;
        } else if (eq_col_idx != cidx) {
            all_same_col_eq = false;
        }
    }

    const size_t max_sigs_per_chunk =
        (all_same_col_eq && have_eq_col) ? kMaxSameColEqFusedDisjuncts : kMaxGeneralFusedDisjuncts;

    // Bucket branches by identical canonical filter signature in first-seen order.
    std::vector<std::vector<FuseableScalarAggBranch*>> buckets;
    std::map<std::string, size_t> sig_to_bucket;
    for (size_t b = 0; b < group.size(); ++b) {
        std::string full_sig;
        for (size_t k = 0; k < branch_ckeys[b].size(); ++k) {
            if (k > 0) full_sig.push_back('&');
            full_sig += branch_ckeys[b][k].first;
        }
        auto it = sig_to_bucket.find(full_sig);
        if (it == sig_to_bucket.end()) {
            const size_t bidx = buckets.size();
            sig_to_bucket.emplace(std::move(full_sig), bidx);
            buckets.push_back({group[b]});
        } else {
            buckets[it->second].push_back(group[b]);
        }
    }

    if (buckets.size() <= max_sigs_per_chunk) {
        return {group};
    }

    // Pack distinct-signature buckets into chunks of at most max_sigs_per_chunk buckets.
    std::vector<std::vector<std::vector<FuseableScalarAggBranch*>>> chunk_buckets;
    for (auto& bkt : buckets) {
        if (chunk_buckets.empty() || chunk_buckets.back().size() >= max_sigs_per_chunk) {
            chunk_buckets.push_back({});
        }
        chunk_buckets.back().push_back(std::move(bkt));
    }

    // Ensure the trailing chunk has >= 2 branches so no single branch is left unfused:
    // the preceding chunk has max_sigs_per_chunk (>= 16) buckets, so moving 1 bucket
    // keeps both chunks >= 2 branches and <= max_sigs_per_chunk distinct signatures.
    if (chunk_buckets.size() >= 2 &&
        chunk_buckets.back().size() == 1 &&
        chunk_buckets.back()[0].size() == 1 &&
        chunk_buckets[chunk_buckets.size() - 2].size() >= 3) {
        auto borrowed = std::move(chunk_buckets[chunk_buckets.size() - 2].back());
        chunk_buckets[chunk_buckets.size() - 2].pop_back();
        chunk_buckets.back().insert(chunk_buckets.back().begin(), std::move(borrowed));
    }

    std::vector<std::vector<FuseableScalarAggBranch*>> chunks;
    chunks.reserve(chunk_buckets.size());
    for (auto& cb : chunk_buckets) {
        std::vector<FuseableScalarAggBranch*> flat;
        for (auto& bkt : cb) {
            for (auto* br : bkt) {
                flat.push_back(br);
            }
        }
        chunks.push_back(std::move(flat));
    }
    return chunks;
}

std::unique_ptr<LogicalOperator> BuildFusedScalarAggBranch(
    std::vector<FuseableScalarAggBranch*>& group,
    const std::set<BindingKey>& ext_refs,
    size_t& next_table_index,
    std::map<BindingKey, ColumnBinding>& combined_rewrite_map) {
    if (group.size() < 2) {
        return nullptr;
    }

    // Verify at least one binding produced by this group is externally referenced.
    std::vector<std::pair<FuseableScalarAggBranch*, BindingKey>> needed_outputs;
    for (auto* br : group) {
        for (const auto& kv : br->output_binding_exprs) {
            if (ext_refs.count(kv.first) > 0) {
                needed_outputs.push_back({br, kv.first});
            }
        }
    }
    if (needed_outputs.empty()) {
        return nullptr;
    }

    const LogicalGet& tmpl = *group[0]->orig_get;
    const TableIndex fused_get_tidx{++next_table_index};
    auto fused_get = std::make_unique<LogicalGet>(
        fused_get_tidx, tmpl.pg_rtindex, tmpl.relid, tmpl.table_name);
    fused_get->output_names = tmpl.output_names;
    fused_get->output_types = tmpl.output_types;
    fused_get->is_partitioned = tmpl.is_partitioned;
    fused_get->partitions = tmpl.partitions;
    fused_get->tablesample = tmpl.tablesample;
    size_t max_est_card = tmpl.estimated_cardinality;
    for (auto* br : group) {
        max_est_card = std::max(max_est_card, br->orig_get->estimated_cardinality);
    }
    fused_get->estimated_cardinality = std::max<size_t>(1, max_est_card);

    // Remap each branch's filter conjuncts and aggregate expressions onto fused_get_tidx,
    // and compute canonical conjunct keys per branch.
    std::vector<std::vector<std::pair<std::string, std::unique_ptr<Expression>>>> branch_keyed_conjuncts(
        group.size());
    for (size_t b = 0; b < group.size(); ++b) {
        auto* br = group[b];
        std::map<BindingKey, ColumnBinding> get_remap;
        for (size_t col = 0; col < tmpl.output_types.size(); ++col) {
            get_remap[{br->orig_get->table_index.index, col}] =
                ColumnBinding{fused_get_tidx, ProjectionIndex{col}};
        }
        for (auto& ce : br->filter_conjuncts) {
            RewriteBindingsInExpr(ce.get(), get_remap);
            bool ok = true;
            std::string ckey = CanonicalSingleGetFilterKey(ce.get(), fused_get_tidx.index, ok);
            if (!ok) {
                return nullptr;
            }
            // Deduplicate identical conjuncts within the same branch.
            bool dup = false;
            for (const auto& existing : branch_keyed_conjuncts[b]) {
                if (existing.first == ckey) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                branch_keyed_conjuncts[b].push_back({std::move(ckey), std::move(ce)});
            }
        }
        for (auto& ae : br->inlined_aggs) {
            RewriteBindingsInExpr(ae.get(), get_remap);
        }
    }

    // Intersect canonical conjunct keys across all branches -> common scan filters.
    std::set<std::string> common_keys;
    for (const auto& kv : branch_keyed_conjuncts[0]) {
        bool in_all = true;
        for (size_t b = 1; b < group.size(); ++b) {
            bool found = false;
            for (const auto& okv : branch_keyed_conjuncts[b]) {
                if (okv.first == kv.first) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                in_all = false;
                break;
            }
        }
        if (in_all) {
            common_keys.insert(kv.first);
        }
    }
    for (const auto& kv : branch_keyed_conjuncts[0]) {
        if (common_keys.count(kv.first) > 0) {
            fused_get->filters.push_back(kv.second->Copy());
        }
    }

    // Build residual predicate R_b for each branch, canonicalizing identical residuals
    // so PhysicalPlanGenerator interns shared FILTER pre-projections cleanly.
    std::vector<const Expression*> branch_residuals(group.size(), nullptr);
    std::vector<std::pair<std::string, std::unique_ptr<Expression>>> unique_residuals;
    bool all_branches_have_residual = true;
    for (size_t b = 0; b < group.size(); ++b) {
        std::vector<std::unique_ptr<Expression>> rem;
        for (auto& kv : branch_keyed_conjuncts[b]) {
            if (common_keys.count(kv.first) == 0) {
                rem.push_back(std::move(kv.second));
            }
        }
        if (rem.empty()) {
            all_branches_have_residual = false;
            branch_residuals[b] = nullptr;
            continue;
        }
        auto res_expr = CombineConjunctsAnd(std::move(rem));
        bool ok = true;
        std::string rkey = CanonicalSingleGetFilterKey(res_expr.get(), fused_get_tidx.index, ok);
        if (!ok) {
            return nullptr;
        }
        const Expression* canon_ptr = nullptr;
        for (const auto& uq : unique_residuals) {
            if (uq.first == rkey) {
                canon_ptr = uq.second.get();
                break;
            }
        }
        if (canon_ptr == nullptr) {
            unique_residuals.push_back({std::move(rkey), std::move(res_expr)});
            canon_ptr = unique_residuals.back().second.get();
        }
        branch_residuals[b] = canon_ptr;
    }

    // If every branch has a residual filter and the number of distinct disjuncts is
    // bounded, push OR(unique_residuals...) down into fused_get->filters.
    // Same-column equalities compile to a single IN_LIST index/hash lookup (cap 64),
    // while general multi-column disjunctions align with pg_access_path bitmap OR (cap 32).
    bool residuals_all_same_col_eq = !unique_residuals.empty();
    size_t shared_eq_col = 0;
    for (size_t u = 0; u < unique_residuals.size() && residuals_all_same_col_eq; ++u) {
        size_t col_idx = 0;
        if (!TryExtractSingleColEqColIdx(unique_residuals[u].second.get(), fused_get_tidx.index, col_idx)) {
            residuals_all_same_col_eq = false;
        } else if (u == 0) {
            shared_eq_col = col_idx;
        } else if (col_idx != shared_eq_col) {
            residuals_all_same_col_eq = false;
        }
    }
    const size_t max_or_pushdown = residuals_all_same_col_eq ? 64 : 32;
    if (all_branches_have_residual && !unique_residuals.empty() &&
        unique_residuals.size() <= max_or_pushdown) {
        if (unique_residuals.size() == 1) {
            fused_get->filters.push_back(unique_residuals[0].second->Copy());
            // The sole residual predicate is now enforced at scan time for every branch!
            std::fill(branch_residuals.begin(), branch_residuals.end(), nullptr);
        } else {
            auto disj = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
            disj->return_type = core::LogicalType::Boolean();
            disj->children.reserve(unique_residuals.size());
            for (const auto& uq : unique_residuals) {
                disj->children.push_back(uq.second->Copy());
            }
            fused_get->filters.push_back(std::move(disj));
        }
    }

    // Build fused ungrouped LogicalAggregate, deduplicating identical (agg, filter_expr)s.
    const TableIndex fused_grp_tidx{++next_table_index};
    const TableIndex fused_agg_tidx{++next_table_index};
    auto fused_agg = std::make_unique<LogicalAggregate>(fused_grp_tidx, fused_agg_tidx);
    fused_agg->estimated_cardinality = 1;

    std::map<size_t, size_t> canon_get_map{{fused_get_tidx.index, 0}};
    std::vector<std::pair<std::string, size_t>> seen_agg_sigs;
    std::vector<std::map<BindingKey, ColumnBinding>> per_branch_agg_map(group.size());

    for (size_t b = 0; b < group.size(); ++b) {
        auto* br = group[b];
        const Expression* res = branch_residuals[b];
        for (size_t j = 0; j < br->inlined_aggs.size(); ++j) {
            auto& cand = br->inlined_aggs[j];
            if (res != nullptr) {
                if (cand->filter_expr != nullptr) {
                    std::vector<std::unique_ptr<Expression>> fparts;
                    fparts.push_back(res->Copy());
                    fparts.push_back(std::move(cand->filter_expr));
                    cand->filter_expr = CombineConjunctsAnd(std::move(fparts));
                } else {
                    cand->filter_expr = res->Copy();
                }
            }
            bool ok = true;
            std::string asig = CanonicalizeExpr(cand.get(), canon_get_map, ok);
            size_t target_idx = SIZE_MAX;
            if (ok) {
                for (const auto& s : seen_agg_sigs) {
                    if (s.first == asig &&
                        fused_agg->expressions[s.second]->return_type.ExactEquals(cand->return_type)) {
                        target_idx = s.second;
                        break;
                    }
                }
            }
            if (target_idx == SIZE_MAX) {
                target_idx = fused_agg->expressions.size();
                if (ok) {
                    seen_agg_sigs.push_back({std::move(asig), target_idx});
                }
                const std::string aname = (j < br->agg_names.size() ? br->agg_names[j] : "agg") +
                                          "_f" + std::to_string(target_idx);
                fused_agg->aggregate_names.push_back(aname);
                fused_agg->expressions.push_back(std::move(cand));
            }
            per_branch_agg_map[b][{br->orig_agg->aggregate_index.index, j}] =
                ColumnBinding{fused_agg_tidx, ProjectionIndex{target_idx}};
        }
    }

    // Populate fused_get->projected_columns from all filter and aggregate column refs.
    std::set<BindingKey> get_col_refs;
    for (const auto& gf : fused_get->filters) {
        CollectBindingsInExpr(gf.get(), get_col_refs);
    }
    for (const auto& ae : fused_agg->expressions) {
        CollectBindingsInExpr(ae.get(), get_col_refs);
    }
    for (const auto& ref : get_col_refs) {
        if (ref.first == fused_get_tidx.index && ref.second < fused_get->output_types.size()) {
            EnsureProjectedColumn(*fused_get, ProjectionIndex{ref.second});
        }
    }
    if (fused_get->projected_columns.empty()) {
        EnsureProjectedColumn(*fused_get, ProjectionIndex{0});
    }

    fused_agg->children.push_back(std::move(fused_get));

    // Rewrite each needed external binding's output expression onto fused_agg_tidx.
    bool all_passthrough = true;
    for (auto& item : needed_outputs) {
        FuseableScalarAggBranch* br = item.first;
        size_t b_idx = 0;
        while (b_idx < group.size() && group[b_idx] != br) {
            ++b_idx;
        }
        auto& out_expr = br->output_binding_exprs[item.second];
        RewriteBindingsInExpr(out_expr.get(), per_branch_agg_map[b_idx]);
        if (!out_expr || out_expr->type != ExpressionType::BOUND_COLUMN_REF) {
            all_passthrough = false;
            continue;
        }
        const auto* cr = static_cast<const BoundColumnRefExpression*>(out_expr.get());
        if (cr->binding.table_index != fused_agg_tidx ||
            cr->binding.column_index.index >= fused_agg->expressions.size() ||
            !cr->return_type.ExactEquals(
                fused_agg->expressions[cr->binding.column_index.index]->return_type)) {
            all_passthrough = false;
        }
    }

    if (all_passthrough) {
        for (const auto& item : needed_outputs) {
            const auto* cr = static_cast<const BoundColumnRefExpression*>(
                item.first->output_binding_exprs[item.second].get());
            combined_rewrite_map[item.second] = cr->binding;
        }
        return fused_agg;
    }

    const TableIndex fused_proj_tidx{++next_table_index};
    auto fused_proj = std::make_unique<LogicalProjection>(fused_proj_tidx);
    fused_proj->estimated_cardinality = 1;
    for (auto& item : needed_outputs) {
        auto& out_expr = item.first->output_binding_exprs[item.second];
        size_t existing_pos = SIZE_MAX;
        for (size_t p = 0; p < fused_proj->expressions.size(); ++p) {
            if (fused_proj->expressions[p]->Equals(*out_expr) &&
                fused_proj->expressions[p]->return_type.ExactEquals(out_expr->return_type)) {
                existing_pos = p;
                break;
            }
        }
        if (existing_pos == SIZE_MAX) {
            existing_pos = fused_proj->expressions.size();
            fused_proj->output_names.push_back("fused_c" + std::to_string(existing_pos));
            fused_proj->expressions.push_back(std::move(out_expr));
        }
        combined_rewrite_map[item.second] = ColumnBinding{fused_proj_tidx, ProjectionIndex{existing_pos}};
    }
    fused_proj->children.push_back(std::move(fused_agg));
    return fused_proj;
}

bool IsUnconditionalSingleJoin(const LogicalOperator* op) noexcept {
    if (!op || op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        op->children.size() != 2 || !op->children[0] || !op->children[1]) {
        return false;
    }
    const auto* join = static_cast<const LogicalComparisonJoin*>(op);
    return join->join_type == JOIN_SINGLE &&
           !join->dependent &&
           !join->has_mark_index &&
           !join->null_keys_match &&
           join->conditions.empty();
}

bool TryFuseUncorrelatedSingleTableScalarAggs(std::unique_ptr<LogicalOperator>& root,
                                              std::unique_ptr<LogicalOperator>& node,
                                              size_t& next_table_index,
                                              bool parent_is_positional = true) {
    if (!node) {
        return false;
    }

    if (IsUnconditionalSingleJoin(node.get())) {
        // Extract the full contiguous unconditional JOIN_SINGLE spine (including
        // `base` at slot 0 so `FROM (SELECT agg ...) s1` fuses with SELECT-list
        // scalar aggregates over the same relation).
        auto detach_single_spine = [](std::unique_ptr<LogicalOperator> spine_root) {
            std::vector<std::unique_ptr<LogicalOperator>> right_rev;
            std::unique_ptr<LogicalOperator> cur = std::move(spine_root);
            while (IsUnconditionalSingleJoin(cur.get())) {
                right_rev.push_back(std::move(cur->children[1]));
                cur = std::move(cur->children[0]);
            }
            std::vector<std::unique_ptr<LogicalOperator>> all;
            all.reserve(1 + right_rev.size());
            all.push_back(std::move(cur));
            for (auto it = right_rev.rbegin(); it != right_rev.rend(); ++it) {
                all.push_back(std::move(*it));
            }
            return all;
        };

        auto rebuild_single_spine = [](std::vector<std::unique_ptr<LogicalOperator>>& all) {
            std::unique_ptr<LogicalOperator> acc;
            size_t base_card = 1;
            for (auto& br : all) {
                if (!br) continue;
                if (!acc) {
                    base_card = br->estimated_cardinality;
                    acc = std::move(br);
                } else {
                    auto j = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE);
                    j->dependent = false;
                    j->estimated_cardinality = base_card;
                    j->children.push_back(std::move(acc));
                    j->children.push_back(std::move(br));
                    acc = std::move(j);
                }
            }
            return acc;
        };

        std::vector<std::unique_ptr<LogicalOperator>> all_branches =
            detach_single_spine(std::move(node));
        node = rebuild_single_spine(all_branches);

        // Collect slot pointers along the rebuilt spine and recurse into base & branches.
        std::vector<std::unique_ptr<LogicalOperator>*> branch_slots_rev;
        std::unique_ptr<LogicalOperator>* base_slot = &node;
        while (IsUnconditionalSingleJoin(base_slot->get())) {
            branch_slots_rev.push_back(&(*base_slot)->children[1]);
            base_slot = &(*base_slot)->children[0];
        }
        bool changed = TryFuseUncorrelatedSingleTableScalarAggs(
            root, *base_slot, next_table_index, parent_is_positional);
        for (auto it = branch_slots_rev.rbegin(); it != branch_slots_rev.rend(); ++it) {
            if (TryFuseUncorrelatedSingleTableScalarAggs(
                    root, **it, next_table_index, parent_is_positional)) {
                changed = true;
            }
        }

        if (parent_is_positional) {
            return changed;
        }

        // Re-extract the spine and fuse eligible branches (including slot 0 if it is
        // itself an ungrouped single-table scalar aggregate).
        all_branches = detach_single_spine(std::move(node));

        std::vector<FuseableScalarAggBranch> extracted(all_branches.size());
        std::map<FusedRelationKey, std::vector<FuseableScalarAggBranch*>> groups;
        for (size_t i = 0; i < all_branches.size(); ++i) {
            if (TryExtractFuseableScalarAggBranch(all_branches[i].get(), i, extracted[i])) {
                groups[MakeFusedRelationKey(*extracted[i].orig_get)].push_back(&extracted[i]);
            }
        }

        bool has_fuseable_group = false;
        for (const auto& kv : groups) {
            if (kv.second.size() >= 2) {
                has_fuseable_group = true;
                break;
            }
        }
        if (!has_fuseable_group) {
            node = rebuild_single_spine(all_branches);
            return changed;
        }

        // Put spine back temporarily so CollectReferencedBindingsOutside sees `root`.
        node = rebuild_single_spine(all_branches);
        std::set<const LogicalOperator*> skip_nodes;
        for (const auto& kv : groups) {
            if (kv.second.size() >= 2) {
                for (const auto* br : kv.second) {
                    skip_nodes.insert(br->root_op);
                }
            }
        }
        std::set<BindingKey> ext_refs;
        CollectReferencedBindingsOutside(root.get(), skip_nodes, ext_refs);

        // Detach spine again to build fused branches.
        all_branches = detach_single_spine(std::move(node));

        std::map<BindingKey, ColumnBinding> combined_rewrite_map;
        std::vector<bool> consumed(all_branches.size(), false);
        std::vector<std::unique_ptr<LogicalOperator>> new_branches;
        new_branches.reserve(all_branches.size());
        bool fused_any = false;

        for (size_t i = 0; i < all_branches.size(); ++i) {
            if (consumed[i]) {
                continue;
            }
            if (extracted[i].orig_get != nullptr) {
                auto git = groups.find(MakeFusedRelationKey(*extracted[i].orig_get));
                if (git != groups.end() && git->second.size() >= 2) {
                    auto chunks = PartitionScalarAggGroupIntoChunks(git->second);
                    for (auto& chunk : chunks) {
                        if (chunk.size() < 2) {
                            continue;
                        }
                        auto fused_op = BuildFusedScalarAggBranch(
                            chunk, ext_refs, next_table_index, combined_rewrite_map);
                        if (fused_op != nullptr) {
                            for (const auto* br : chunk) {
                                consumed[br->branch_pos] = true;
                            }
                            new_branches.push_back(std::move(fused_op));
                            fused_any = true;
                        }
                    }
                    groups.erase(git);
                    if (consumed[i]) {
                        continue;
                    }
                }
            }
            new_branches.push_back(std::move(all_branches[i]));
        }

        node = rebuild_single_spine(new_branches);
        if (fused_any && !combined_rewrite_map.empty()) {
            RewriteBindingsInSubtree(root.get(), combined_rewrite_map);
        }
        return changed || fused_any;
    }

    if (node->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
        node->children.size() == 2 && node->children[0] && node->children[1]) {
        // Flatten contiguous LOGICAL_CROSS_PRODUCT tree.
        std::vector<std::unique_ptr<LogicalOperator>> items;
        std::function<void(std::unique_ptr<LogicalOperator>)> collect_cp =
            [&](std::unique_ptr<LogicalOperator> cur) {
                if (cur && cur->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
                    cur->children.size() == 2 && cur->children[0] && cur->children[1]) {
                    collect_cp(std::move(cur->children[0]));
                    collect_cp(std::move(cur->children[1]));
                    return;
                }
                items.push_back(std::move(cur));
            };
        collect_cp(std::move(node));

        auto rebuild_cp = [&](std::vector<std::unique_ptr<LogicalOperator>>& list) {
            std::unique_ptr<LogicalOperator> acc;
            for (auto& it : list) {
                if (!it) continue;
                if (!acc) {
                    acc = std::move(it);
                } else {
                    auto cp = std::make_unique<LogicalCrossProduct>();
                    const size_t lc = acc->estimated_cardinality;
                    const size_t rc = it->estimated_cardinality;
                    cp->estimated_cardinality = (lc == 0 || rc == 0) ? 0 : lc * rc;
                    cp->children.push_back(std::move(acc));
                    cp->children.push_back(std::move(it));
                    acc = std::move(cp);
                }
            }
            return acc;
        };

        node = rebuild_cp(items);

        // Recurse into non-CP leaf slots.
        std::vector<std::unique_ptr<LogicalOperator>*> leaf_slots;
        std::function<void(std::unique_ptr<LogicalOperator>&)> find_cp_leaves =
            [&](std::unique_ptr<LogicalOperator>& cur) {
                if (cur && cur->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
                    cur->children.size() == 2 && cur->children[0] && cur->children[1]) {
                    find_cp_leaves(cur->children[0]);
                    find_cp_leaves(cur->children[1]);
                    return;
                }
                leaf_slots.push_back(&cur);
            };
        find_cp_leaves(node);
        bool changed = false;
        for (auto* slot : leaf_slots) {
            if (TryFuseUncorrelatedSingleTableScalarAggs(
                    root, *slot, next_table_index, parent_is_positional)) {
                changed = true;
            }
        }

        if (parent_is_positional) {
            return changed;
        }

        items.clear();
        collect_cp(std::move(node));

        std::vector<FuseableScalarAggBranch> extracted(items.size());
        std::map<FusedRelationKey, std::vector<FuseableScalarAggBranch*>> groups;
        for (size_t i = 0; i < items.size(); ++i) {
            if (TryExtractFuseableScalarAggBranch(items[i].get(), i, extracted[i])) {
                groups[MakeFusedRelationKey(*extracted[i].orig_get)].push_back(&extracted[i]);
            }
        }
        bool has_fuseable_group = false;
        for (const auto& kv : groups) {
            if (kv.second.size() >= 2) {
                has_fuseable_group = true;
                break;
            }
        }
        if (!has_fuseable_group) {
            node = rebuild_cp(items);
            return changed;
        }

        node = rebuild_cp(items);
        std::set<const LogicalOperator*> skip_nodes;
        for (const auto& kv : groups) {
            if (kv.second.size() >= 2) {
                for (const auto* br : kv.second) {
                    skip_nodes.insert(br->root_op);
                }
            }
        }
        std::set<BindingKey> ext_refs;
        CollectReferencedBindingsOutside(root.get(), skip_nodes, ext_refs);

        items.clear();
        collect_cp(std::move(node));

        std::map<BindingKey, ColumnBinding> combined_rewrite_map;
        std::vector<bool> consumed(items.size(), false);
        std::vector<std::unique_ptr<LogicalOperator>> new_items;
        new_items.reserve(items.size());
        bool fused_any = false;

        for (size_t i = 0; i < items.size(); ++i) {
            if (consumed[i]) {
                continue;
            }
            if (extracted[i].orig_get != nullptr) {
                auto git = groups.find(MakeFusedRelationKey(*extracted[i].orig_get));
                if (git != groups.end() && git->second.size() >= 2) {
                    auto chunks = PartitionScalarAggGroupIntoChunks(git->second);
                    for (auto& chunk : chunks) {
                        if (chunk.size() < 2) {
                            continue;
                        }
                        auto fused_op = BuildFusedScalarAggBranch(
                            chunk, ext_refs, next_table_index, combined_rewrite_map);
                        if (fused_op != nullptr) {
                            for (const auto* br : chunk) {
                                consumed[br->branch_pos] = true;
                            }
                            new_items.push_back(std::move(fused_op));
                            fused_any = true;
                        }
                    }
                    groups.erase(git);
                    if (consumed[i]) {
                        continue;
                    }
                }
            }
            new_items.push_back(std::move(items[i]));
        }

        node = rebuild_cp(new_items);
        if (fused_any && !combined_rewrite_map.empty()) {
            RewriteBindingsInSubtree(root.get(), combined_rewrite_map);
        }
        return changed || fused_any;
    }

    bool changed = false;
    for (size_t c = 0; c < node->children.size(); ++c) {
        bool child_positional = parent_is_positional;
        switch (node->type) {
            case LogicalOperatorType::LOGICAL_PROJECTION:
            case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
                child_positional = false;
                break;
            case LogicalOperatorType::LOGICAL_SET_OPERATION:
                child_positional = true;
                break;
            case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
                // Producer child 0 maps outputs via explicit `output_bindings`.
                child_positional = (c == 0) ? false : parent_is_positional;
                break;
            case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
                child_positional = (c < 2) ? false : parent_is_positional;
                break;
            default:
                break;
        }
        if (TryFuseUncorrelatedSingleTableScalarAggs(
                root, node->children[c], next_table_index, child_positional)) {
            changed = true;
        }
    }
    return changed;
}

bool ContainsRecursiveCte(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    if (op->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE) {
        return true;
    }
    for (const auto& child : op->children) {
        if (ContainsRecursiveCte(child.get())) {
            return true;
        }
    }
    return false;
}

} // namespace

OptimizerPass CommonSubplanElimination::Pass() const {
    return OptimizerPass::COMMON_SUBPLAN_ELIMINATION;
}

std::unique_ptr<LogicalOperator> CommonSubplanElimination::Optimize(std::unique_ptr<LogicalOperator> plan) {
    if (!plan) {
        return nullptr;
    }

    if (ContainsRecursiveCte(plan.get())) {
        for (auto& child : plan->children) {
            child = Optimize(std::move(child));
        }
        return plan;
    }

    size_t next_table_index = FindMaxTableIndex(plan.get()) + 100;

    // Pass 0: Uncorrelated single-table scalar aggregate fusion (e.g. TPC-DS Q09).
    TryFuseUncorrelatedSingleTableScalarAggs(plan, plan, next_table_index);

    // Pass 1: Correlated scale-invariant delim-aggregate reuse (e.g. TPC-H Q17).
    for (int round = 0; round < 4; ++round) {
        if (!TryRewriteDelimScaleInvariantAgg(plan, plan, next_table_index)) {
            break;
        }
    }

    // Pass 2: Self-join filtered-aggregate reuse via eager aggregation (e.g. TPC-H Q18).
    for (int round = 0; round < 4; ++round) {
        if (!TryRewriteSelfJoinFilteredAgg(plan, next_table_index)) {
            break;
        }
    }

    // Pass 3: General common subplan elimination (e.g. TPC-H Q15, Q11, Q02, views/CTEs).
    for (int round = 0; round < 8; ++round) {
        if (!RunOneCseRound(plan, next_table_index)) {
            break;
        }
    }

    return plan;
}

} // namespace yaap
