#include "optimizer_core.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <utility>

#include "optimizer/logical/constant_null_folding.hpp"
#include "optimizer/logical/expression_rewriters.hpp"
#include "optimizer/logical/filter_rewrite_utils.hpp"
#include "optimizer/logical/logical_utils.hpp"
#include "optimizer/logical/mark_join_normalization.hpp"

namespace yaap {

namespace {

bool IsParamConstant(const BoundConstantExpression* c) {
    return c && !c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0;
}

bool IsNanConstant(const BoundConstantExpression* c) {
    return c && !c->IsNull() && (c->Text() == "NaN" || c->Text() == "nan" || c->Text() == "NAN");
}

bool TryParseStrictInt64(const std::string& s, int64_t& out) {
    if (s.empty()) {
        return false;
    }
    size_t start = 0;
    if (s[0] == '-') {
        if (s.size() == 1) {
            return false;
        }
        start = 1;
    }
    for (size_t i = start; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
    }
    char* end = nullptr;
    errno = 0;
    long long val = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        return false;
    }
    out = static_cast<int64_t>(val);
    return true;
}

bool IsKnownStringType(core::LogicalType type) {
    return type.IsStringLike() ||
           type.id == core::LogicalTypeId::TINYINT ||
           (type.id == core::LogicalTypeId::EXTERNAL &&
            type.physical_type == core::PhysicalType::FIXED_BYTES);
}

bool HasNonNumericChar(const std::string& s) {
    if (s.empty()) {
        return true;
    }
    for (unsigned char ch : s) {
        if (!std::isdigit(ch) && ch != '.' && ch != '+' && ch != '-' && ch != 'e' && ch != 'E') {
            return true;
        }
    }
    return false;
}

std::string TrimTrailingSpaces(const std::string& s) {
    size_t end = s.size();
    while (end > 0 && s[end - 1] == ' ') {
        --end;
    }
    return s.substr(0, end);
}

const BoundConstantExpression* UnwrapConstantExpr(const Expression* expr) {
    while (expr) {
        if (expr->type == ExpressionType::BOUND_CONSTANT) {
            return static_cast<const BoundConstantExpression*>(expr);
        }
        if (expr->type == ExpressionType::BOUND_CAST) {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            const auto kid = cast->bound_fn.native_kernel_id;
            if (kid == yaap::core::NativeKernelId::kCastReinterpret ||
                kid == yaap::core::NativeKernelId::kCastBpcharTrim) {
                expr = cast->child.get();
                continue;
            }
            if (cast->child &&
                cast->child->return_type.IsIntegral() &&
                cast->return_type.IsIntegral() &&
                cast->child->return_type.id != core::LogicalTypeId::BOOLEAN &&
                cast->return_type.id != core::LogicalTypeId::BOOLEAN) {
                const auto src_id = cast->child->return_type.id;
                const auto dst_id = cast->return_type.id;
                const bool widening =
                    (dst_id == core::LogicalTypeId::BIGINT) ||
                    (dst_id == core::LogicalTypeId::INTEGER &&
                     (src_id == core::LogicalTypeId::TINYINT ||
                      src_id == core::LogicalTypeId::SMALLINT ||
                      src_id == core::LogicalTypeId::INTEGER)) ||
                    (dst_id == core::LogicalTypeId::SMALLINT &&
                     (src_id == core::LogicalTypeId::TINYINT ||
                      src_id == core::LogicalTypeId::SMALLINT));
                if (widening) {
                    expr = cast->child.get();
                    continue;
                }
            }
            return nullptr;
        }
        if (expr->type == ExpressionType::BOUND_FUNCTION) {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->children.size() == 1 && core::IsStringCastFunctionName(fn->function_name)) {
                expr = fn->children[0].get();
                continue;
            }
        }
        return nullptr;
    }
    return nullptr;
}

bool CanFoldStaticComparison(const BoundFunctionExpression* fn,
                             const BoundConstantExpression* c0,
                             const BoundConstantExpression* c1,
                             std::string& out_s0,
                             std::string& out_s1) {
    if (fn->return_type.id != core::LogicalTypeId::BOOLEAN) {
        return false;
    }
    if (fn->bound_fn.IsValid() && fn->bound_fn.provider != core::FunctionProviderKind::NATIVE) {
        return false;
    }
    const core::LogicalType types[4] = {
        fn->children[0]->return_type,
        fn->children[1]->return_type,
        c0->return_type,
        c1->return_type,
    };
    for (const auto& t : types) {
        if ((t.IsStringLike() || t.id == core::LogicalTypeId::EXTERNAL || t.IsNested()) &&
            !t.SupportsByteHashEq()) {
            return false;
        }
    }
    const bool trim0 = fn->children[0]->return_type.TrimsTrailingSpaces() ||
                       c0->return_type.TrimsTrailingSpaces();
    const bool trim1 = fn->children[1]->return_type.TrimsTrailingSpaces() ||
                       c1->return_type.TrimsTrailingSpaces();
    out_s0 = trim0 ? TrimTrailingSpaces(c0->Text()) : c0->Text();
    out_s1 = trim1 ? TrimTrailingSpaces(c1->Text()) : c1->Text();
    return true;
}

bool IsExpressionStaticallyTrue(const Expression* expr) {
    if (!expr || expr->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
    if (fn->function_name != "=" || fn->children.size() != 2) {
        return false;
    }
    const auto* c0 = UnwrapConstantExpr(fn->children[0].get());
    const auto* c1 = UnwrapConstantExpr(fn->children[1].get());
    if (!c0 || !c1 || c0->IsNull() || c1->IsNull() ||
        IsParamConstant(c0) || IsParamConstant(c1) ||
        IsNanConstant(c0) || IsNanConstant(c1)) {
        return false;
    }
    std::string s0, s1;
    if (!CanFoldStaticComparison(fn, c0, c1, s0, s1)) {
        return false;
    }
    return s0 == s1;
}

bool IsExpressionStaticallyFalse(const Expression* expr) {
    if (!expr) {
        return false;
    }
    if (expr->type == ExpressionType::BOUND_CONSTANT) {
        const auto* c = static_cast<const BoundConstantExpression*>(expr);
        if (IsParamConstant(c) || (c->runtime_derived && !c->from_not_null_test)) {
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
    if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
        const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
        if (conj->conjunction_kind == ConjunctionKind::AND) {
            for (const auto& ch : conj->children) {
                if (IsExpressionStaticallyFalse(ch.get())) {
                    return true;
                }
            }
            return false;
        }
        if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty()) {
            for (const auto& ch : conj->children) {
                if (!IsExpressionStaticallyFalse(ch.get())) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }
    if (expr->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
    if (fn->children.size() != 2) {
        return false;
    }
    if ((fn->function_name == "<" || fn->function_name == ">" ||
         fn->function_name == "<>" || fn->function_name == "!=") &&
        fn->children[0] && fn->children[1] &&
        fn->children[0]->return_type.ExactEquals(fn->children[1]->return_type) &&
        fn->bound_fn.IsValid() &&
        fn->bound_fn.provider == core::FunctionProviderKind::NATIVE) {
        auto unwrap_col_ref = [](const Expression* e) -> const BoundColumnRefExpression* {
            while (e && e->type == ExpressionType::BOUND_CAST) {
                const auto* cast = static_cast<const BoundCastExpression*>(e);
                if (cast->bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret) {
                    e = cast->child.get();
                    continue;
                }
                break;
            }
            return (e && e->type == ExpressionType::BOUND_COLUMN_REF)
                       ? static_cast<const BoundColumnRefExpression*>(e)
                       : nullptr;
        };
        const auto* r0 = unwrap_col_ref(fn->children[0].get());
        const auto* r1 = unwrap_col_ref(fn->children[1].get());
        if (r0 && r1 && r0->binding == r1->binding) {
            return true;
        }
    }
    const auto* c0 = UnwrapConstantExpr(fn->children[0].get());
    const auto* c1 = UnwrapConstantExpr(fn->children[1].get());
    if (!c0 || !c1 || c0->IsNull() || c1->IsNull() ||
        IsParamConstant(c0) || IsParamConstant(c1) ||
        IsNanConstant(c0) || IsNanConstant(c1)) {
        return false;
    }
    std::string s0, s1;
    if (!CanFoldStaticComparison(fn, c0, c1, s0, s1)) {
        return false;
    }
    if (fn->function_name == "=") {
        int64_t v0 = 0, v1 = 0;
        if (TryParseStrictInt64(c0->Text(), v0) && TryParseStrictInt64(c1->Text(), v1)) {
            return v0 != v1;
        }
        const bool both_string_types = IsKnownStringType(c0->return_type) && IsKnownStringType(c1->return_type);
        if (both_string_types || HasNonNumericChar(c0->Text()) || HasNonNumericChar(c1->Text())) {
            return s0 != s1;
        }
        return false;
    }
    if (fn->function_name == "<>" || fn->function_name == "!=") {
        return s0 == s1;
    }
    return false;
}

bool ExprMayThrow(const Expression* expr) {
    if (!expr) {
        return false;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->bound_fn.IsValid()) {
                if (fn->bound_fn.provider != core::FunctionProviderKind::NATIVE ||
                    fn->bound_fn.properties.can_throw_on_active_row) {
                    return true;
                }
            }
            for (const auto& ch : fn->children) {
                if (ExprMayThrow(ch.get())) {
                    return true;
                }
            }
            return ExprMayThrow(fn->filter_expr.get());
        }
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            if (!cast->try_cast && cast->bound_fn.IsValid()) {
                if (cast->bound_fn.provider != core::FunctionProviderKind::NATIVE ||
                    cast->bound_fn.properties.can_throw_on_active_row) {
                    return true;
                }
            }
            return ExprMayThrow(cast->child.get());
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                if (ExprMayThrow(ch.get())) {
                    return true;
                }
            }
            return false;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (ExprMayThrow(chk.when_expr.get()) || ExprMayThrow(chk.then_expr.get())) {
                    return true;
                }
            }
            return ExprMayThrow(c->else_expr.get());
        }
        case ExpressionType::BOUND_AGGREGATE: {
            const auto* agg = static_cast<const BoundAggregateExpression*>(expr);
            for (const auto& ch : agg->children) {
                if (ExprMayThrow(ch.get())) {
                    return true;
                }
            }
            return ExprMayThrow(agg->filter_expr.get());
        }
        default:
            return false;
    }
}

bool IsSafeSetopPushFilter(const Expression* expr) {
    if (!expr || ExprMayThrow(expr)) {
        return false;
    }
    if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
        const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
        for (const auto& ch : conj->children) {
            if (!IsSafeSetopPushFilter(ch.get())) {
                return false;
            }
        }
        return !conj->children.empty();
    }
    if (expr->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
    if (fn->winref != 0 || fn->filter_expr != nullptr) {
        return false;
    }
    auto is_leaf_col_or_const = [](const Expression* op) -> bool {
        if (!op) return false;
        if (op->type == ExpressionType::BOUND_CONSTANT) return true;
        if (op->type == ExpressionType::BOUND_COLUMN_REF) {
            const auto& lt = op->return_type;
            if (lt.IsStringLike() && !lt.SupportsByteHashEq()) return false;
            return true;
        }
        return false;
    };
    if (fn->children.size() == 1 &&
        (fn->function_name == "is_null" || fn->function_name == "is_not_null")) {
        return is_leaf_col_or_const(fn->children[0].get());
    }
    if (fn->children.size() == 2 &&
        (fn->function_name == "=" || fn->function_name == "<>" || fn->function_name == "!=" ||
         fn->function_name == "<" || fn->function_name == "<=" ||
         fn->function_name == ">" || fn->function_name == ">=")) {
        return is_leaf_col_or_const(fn->children[0].get()) &&
               is_leaf_col_or_const(fn->children[1].get());
    }
    return false;
}

bool HasContradictoryConjuncts(const std::vector<std::unique_ptr<Expression>>& exprs) {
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
    std::map<std::pair<size_t, size_t>, ColIntBounds> int_bounds;
    std::map<std::pair<size_t, size_t>, ColStrBounds> str_bounds;

    std::function<bool(const Expression*)> visit = [&](const Expression* e) -> bool {
        if (!e) {
            return false;
        }
        if (IsExpressionStaticallyFalse(e)) {
            return true;
        }
        if (e->type == ExpressionType::BOUND_CONJUNCTION) {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(e);
            if (conj->conjunction_kind == ConjunctionKind::AND) {
                for (const auto& ch : conj->children) {
                    if (visit(ch.get())) {
                        return true;
                    }
                }
            }
            return false;
        }
        if (e->type != ExpressionType::BOUND_FUNCTION) {
            return false;
        }
        const auto* fn = static_cast<const BoundFunctionExpression*>(e);
        if (fn->children.size() != 2 || !fn->children[0] || !fn->children[1]) {
            return false;
        }
        const BoundColumnRefExpression* col = nullptr;
        const BoundConstantExpression* con = nullptr;
        std::string op = fn->function_name;
        if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF) {
            col = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
            con = UnwrapConstantExpr(fn->children[1].get());
        } else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF) {
            col = static_cast<const BoundColumnRefExpression*>(fn->children[1].get());
            con = UnwrapConstantExpr(fn->children[0].get());
            if (op == "<") op = ">";
            else if (op == "<=") op = ">=";
            else if (op == ">") op = "<";
            else if (op == ">=") op = "<=";
        }
        if (!col || !con || IsParamConstant(con) || IsNanConstant(con)) {
            return false;
        }
        const bool is_cross_width_int_cmp =
            col->return_type.IsIntegral() && con->return_type.IsIntegral() &&
            col->return_type.id != core::LogicalTypeId::BOOLEAN &&
            con->return_type.id != core::LogicalTypeId::BOOLEAN;
        if (fn->bound_fn.IsValid() &&
            fn->bound_fn.provider != core::FunctionProviderKind::NATIVE &&
            !is_cross_width_int_cmp) {
            return false;
        }
        if (con->IsNull()) {
            if (op == "=" || op == "<>" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=") {
                return true;
            }
            return false;
        }
        const auto key = std::make_pair(col->binding.table_index.index, col->binding.column_index.index);
        if (col->return_type.IsIntegral()) {
            int64_t cv = 0;
            if (!TryParseStrictInt64(con->Text(), cv)) {
                return false;
            }
            auto& b = int_bounds[key];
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
                if ((b.has_min && b.eq_val < b.min_incl) || (b.has_max && b.eq_val > b.max_incl)) return true;
                for (int64_t nv : b.ne_vals) {
                    if (nv == b.eq_val) return true;
                }
            }
            if (b.has_min && b.has_max && b.min_incl == b.max_incl) {
                for (int64_t nv : b.ne_vals) {
                    if (nv == b.min_incl) return true;
                }
            }
            return false;
        }
        if (IsKnownStringType(col->return_type) && col->return_type.SupportsByteHashEq() &&
            !col->return_type.TrimsTrailingSpaces() && !con->return_type.TrimsTrailingSpaces()) {
            auto& b = str_bounds[key];
            if (op == "=") {
                if (b.has_eq && b.eq_val != con->Text()) return true;
                b.has_eq = true;
                b.eq_val = con->Text();
            } else if (op == "<>" || op == "!=") {
                b.ne_vals.push_back(con->Text());
            } else {
                return false;
            }
            if (b.has_eq) {
                for (const auto& nv : b.ne_vals) {
                    if (nv == b.eq_val) return true;
                }
            }
        }
        return false;
    };

    for (const auto& expr : exprs) {
        if (visit(expr.get())) {
            return true;
        }
    }
    return false;
}

bool SubtreeIsStaticallyEmpty(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* f = static_cast<const LogicalFilter*>(op);
            if (HasContradictoryConjuncts(f->expressions)) {
                return true;
            }
            return !f->children.empty() && SubtreeIsStaticallyEmpty(f->children[0].get());
        }
        case LogicalOperatorType::LOGICAL_GET: {
            const auto* get = static_cast<const LogicalGet*>(op);
            return HasContradictoryConjuncts(get->filters);
        }
        case LogicalOperatorType::LOGICAL_VALUES: {
            const auto* v = static_cast<const LogicalValues*>(op);
            return v->rows.empty();
        }
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return !op->children.empty() && SubtreeIsStaticallyEmpty(op->children[0].get());
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return op->children.size() == 2 &&
                   (SubtreeIsStaticallyEmpty(op->children[0].get()) ||
                    SubtreeIsStaticallyEmpty(op->children[1].get()));
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->children.size() != 2) {
                return false;
            }
            if (j->join_type == JOIN_INNER && HasContradictoryConjuncts(j->conditions)) {
                return true;
            }
            const bool l_empty = SubtreeIsStaticallyEmpty(j->children[0].get());
            const bool r_empty = SubtreeIsStaticallyEmpty(j->children[1].get());
            if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) {
                return l_empty || r_empty;
            }
            if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
                j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE) {
                return l_empty;
            }
            if (j->join_type == JOIN_RIGHT) {
                return r_empty;
            }
            if (j->join_type == JOIN_FULL) {
                return l_empty && r_empty;
            }
            return false;
        }
        default:
            return false;
    }
}

bool SubtreeIsPullUpEmpty(const LogicalOperator* op);
bool SubtreeIsPlanTimePullUpEmpty(const LogicalOperator* op);

bool ExprContainsNoExecAcl(const Expression* e) noexcept {
    if (!e) {
        return false;
    }
    switch (e->type) {
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(e);
            if (fn->bound_fn.IsValid() &&
                (fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0) {
                return true;
            }
            for (const auto& ch : fn->children) {
                if (ExprContainsNoExecAcl(ch.get())) return true;
            }
            return ExprContainsNoExecAcl(fn->filter_expr.get());
        }
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(e);
            if (cast->bound_fn.IsValid() &&
                (cast->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0) {
                return true;
            }
            return ExprContainsNoExecAcl(cast->child.get());
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            for (const auto& ch : static_cast<const BoundConjunctionExpression*>(e)->children) {
                if (ExprContainsNoExecAcl(ch.get())) return true;
            }
            return false;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(e);
            for (const auto& chk : c->case_checks) {
                if (ExprContainsNoExecAcl(chk.when_expr.get()) ||
                    ExprContainsNoExecAcl(chk.then_expr.get())) {
                    return true;
                }
            }
            return ExprContainsNoExecAcl(c->else_expr.get());
        }
        case ExpressionType::BOUND_AGGREGATE: {
            const auto* agg = static_cast<const BoundAggregateExpression*>(e);
            for (const auto& ch : agg->children) {
                if (ExprContainsNoExecAcl(ch.get())) return true;
            }
            if (ExprContainsNoExecAcl(agg->filter_expr.get())) return true;
            for (const auto& ok : agg->order_by) {
                if (ExprContainsNoExecAcl(ok.expr.get())) return true;
            }
            for (const auto& da : agg->direct_args) {
                if (ExprContainsNoExecAcl(da.get())) return true;
            }
            return false;
        }
        default:
            return false;
    }
}

std::unique_ptr<BoundConstantExpression> MakeFalseConstant(bool from_runtime_contradiction = false) {
    auto c = std::make_unique<BoundConstantExpression>(core::Value::Boolean(false));
    c->from_runtime_contradiction = from_runtime_contradiction;
    return c;
}

bool ExprListHasConstFalseOrNull(const std::vector<std::unique_ptr<Expression>>& exprs) noexcept {
    for (const auto& e : exprs) {
        if (!e || e->type != ExpressionType::BOUND_CONSTANT) continue;
        const auto* c = static_cast<const BoundConstantExpression*>(e.get());
        /* Match PostgreSQL 18's restriction_is_always_false: top-level plan-time
         * FALSE/NULL and top-level NullTest (Var IS NULL / NOT (Var IS NOT NULL))
         * on a NOT NULL column turn the relation into a dummy One-Time Filter: false
         * (pruning sibling quals), whereas CASE-folded runtime_derived FALSE or
         * runtime self-comparison contradictions (col > col) do not become
         * plan-time dummy paths in PostgreSQL. */
        if (c->from_runtime_contradiction) continue;
        if (c->runtime_derived && !c->from_not_null_test) continue;
        if (!c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0) continue;
        if (c->IsNull()) return true;
        if (c->return_type.id == core::LogicalTypeId::BOOLEAN &&
            ((c->val.HasInt64() && c->val.GetInt64() == 0) ||
             c->Text() == "false" || c->Text() == "FALSE" || c->Text() == "f" || c->Text() == "0")) {
            return true;
        }
    }
    return false;
}

bool ExprListHasPlanTimeConstFalseOrNull(const std::vector<std::unique_ptr<Expression>>& exprs) noexcept {
    for (const auto& e : exprs) {
        if (!e || e->type != ExpressionType::BOUND_CONSTANT) continue;
        const auto* c = static_cast<const BoundConstantExpression*>(e.get());
        if (c->runtime_derived || c->from_runtime_contradiction) continue;
        if (!c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0) continue;
        if (c->IsNull()) return true;
        if (c->return_type.id == core::LogicalTypeId::BOOLEAN &&
            ((c->val.HasInt64() && c->val.GetInt64() == 0) ||
             c->Text() == "false" || c->Text() == "FALSE" || c->Text() == "f" || c->Text() == "0")) {
            return true;
        }
    }
    return false;
}

bool ExprListHasNoExecAcl(const std::vector<std::unique_ptr<Expression>>& exprs) noexcept {
    for (const auto& e : exprs) {
        if (ExprContainsNoExecAcl(e.get())) return true;
    }
    return false;
}

bool IsSubplanGuaranteedNonThrowing(const LogicalOperator* op);
bool IsDummyRootedGateSubtree(const LogicalOperator* op);

void ForceSubtreeScansEmpty(LogicalOperator* op,
                            bool preserve_limit_barrier = false,
                            bool clear_onetime_gates = false,
                            bool from_runtime_contradiction = false) {
    if (!op) {
        return;
    }
    if (!clear_onetime_gates) {
        if (op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            const auto* proj = static_cast<const LogicalProjection*>(op);
            if (proj->preserve_throwing_expressions &&
                proj->output_names.size() == 1 &&
                proj->output_names[0] == "__yaap_onetime_gate") {
                return;
            }
        }
        if (IsDummyRootedGateSubtree(op) && !IsSubplanGuaranteedNonThrowing(op)) {
            return;
        }
    }
    op->estimated_cardinality = 0;
    if (op->type == LogicalOperatorType::LOGICAL_GET) {
        auto* get = static_cast<LogicalGet*>(op);
        const bool keep_plan_false = ExprListHasConstFalseOrNull(get->filters);
        get->filters.clear();
        get->filters.push_back(
            MakeFalseConstant(from_runtime_contradiction && !keep_plan_false));
        return;
    }
    if (op->type == LogicalOperatorType::LOGICAL_FILTER &&
        (clear_onetime_gates || !preserve_limit_barrier || SubtreeIsPullUpEmpty(op))) {
        auto* filter = static_cast<LogicalFilter*>(op);
        const bool keep_plan_false = ExprListHasConstFalseOrNull(filter->expressions);
        filter->expressions.clear();
        filter->expressions.push_back(
            MakeFalseConstant(from_runtime_contradiction && !keep_plan_false));
    }
    if (op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        auto* agg = static_cast<LogicalAggregate*>(op);
        if (agg->groups.empty()) {
            /* Scalar aggregation over empty input still emits 1 summary row;
             * empty its input subtree without zeroing the aggregate's output. */
            op->estimated_cardinality = 1;
            if (!op->children.empty()) {
                ForceSubtreeScansEmpty(
                    op->children[0].get(), preserve_limit_barrier,
                    clear_onetime_gates, from_runtime_contradiction);
            }
            return;
        }
    }
    for (auto& ch : op->children) {
        ForceSubtreeScansEmpty(ch.get(), preserve_limit_barrier,
                               clear_onetime_gates, from_runtime_contradiction);
    }
}

bool IsSubplanProvablyAtMostOneRow(const LogicalOperator* op) {
    while (op != nullptr) {
        switch (op->type) {
            case LogicalOperatorType::LOGICAL_PROJECTION:
            case LogicalOperatorType::LOGICAL_FILTER:
            case LogicalOperatorType::LOGICAL_ORDER:
                if (op->children.size() != 1 || op->children[0] == nullptr) {
                    return false;
                }
                op = op->children[0].get();
                continue;
            case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
                if (op->children.size() != 2 || op->children[1] == nullptr) {
                    return false;
                }
                op = op->children[1].get();
                continue;
            case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
                if (op->children.size() != 3 || op->children[2] == nullptr) {
                    return false;
                }
                op = op->children[2].get();
                continue;
            case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
                return static_cast<const LogicalAggregate*>(op)->groups.empty();
            case LogicalOperatorType::LOGICAL_DUMMY:
                return true;
            case LogicalOperatorType::LOGICAL_VALUES:
                return static_cast<const LogicalValues*>(op)->rows.size() <= 1;
            case LogicalOperatorType::LOGICAL_LIMIT: {
                const auto* lim = static_cast<const LogicalLimit*>(op);
                if (lim->limit_with_ties || !lim->limit_count) {
                    return false;
                }
                const auto* c = UnwrapConstantExpr(lim->limit_count.get());
                if (!c || c->IsNull() || IsParamConstant(c)) {
                    return false;
                }
                int64_t lv = -1;
                if (c->val.HasInt64()) {
                    lv = c->val.GetInt64();
                } else if (!TryParseStrictInt64(c->Text(), lv)) {
                    return false;
                }
                return lv >= 0 && lv <= 1;
            }
            default:
                return false;
        }
    }
    return false;
}

bool IsGuaranteedNonThrowingPushExpr(const Expression* e) noexcept {
    return core::IsGuaranteedNonThrowingExpr(
        e, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
}

bool IsSubplanGuaranteedNonThrowing(const LogicalOperator* op) {
    if (!op) {
        return true;
    }
    auto all_safe = [](const std::vector<std::unique_ptr<Expression>>& exprs) {
        for (const auto& e : exprs) {
            if (!IsGuaranteedNonThrowingPushExpr(e.get())) {
                return false;
            }
        }
        return true;
    };
    auto non_neg_limit_arg = [](const Expression* e) {
        if (!e) {
            return true;
        }
        const auto* c = UnwrapConstantExpr(e);
        if (!c || c->IsNull() || IsParamConstant(c)) {
            return c != nullptr && c->IsNull();
        }
        int64_t v = -1;
        if (c->val.HasInt64()) {
            v = c->val.GetInt64();
        } else if (!TryParseStrictInt64(c->Text(), v)) {
            return false;
        }
        return v >= 0;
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
        case LogicalOperatorType::LOGICAL_DISTINCT:
            if (!all_safe(static_cast<const LogicalDistinct*>(op)->expressions)) return false;
            break;
        case LogicalOperatorType::LOGICAL_ORDER:
            for (const auto& o : static_cast<const LogicalOrder*>(op)->orders) {
                if (!IsGuaranteedNonThrowingPushExpr(o.expression.get())) return false;
            }
            break;
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            if (!IsGuaranteedNonThrowingPushExpr(lim->limit_count.get()) ||
                !IsGuaranteedNonThrowingPushExpr(lim->limit_offset.get()) ||
                !non_neg_limit_arg(lim->limit_count.get()) ||
                !non_neg_limit_arg(lim->limit_offset.get())) {
                return false;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_VALUES:
            for (const auto& row : static_cast<const LogicalValues*>(op)->rows) {
                if (!all_safe(row)) return false;
            }
            break;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (!all_safe(j->conditions)) return false;
            if (j->join_type == JOIN_SINGLE &&
                !(j->children.size() == 2 &&
                  (IsSubplanProvablyAtMostOneRow(j->children[1].get()) ||
                   SubtreeIsStaticallyEmpty(j->children[1].get())))) {
                return false;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DUMMY:
        case LogicalOperatorType::LOGICAL_DELIM_GET:
        case LogicalOperatorType::LOGICAL_CTE_REF:
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        case LogicalOperatorType::LOGICAL_SET_OPERATION:
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
            break;
        default:
            return false;
    }
    for (const auto& ch : op->children) {
        if (!IsSubplanGuaranteedNonThrowing(ch.get())) return false;
    }
    return true;
}

bool SubtreeIsPullUpEmpty(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_DISTINCT:
            /* Match PostgreSQL's is_simple_subquery (pull_up_subqueries):
             * LIMIT/OFFSET, window functions, and DISTINCT subqueries are
             * pull-up barriers, so outer One-Time Filters and driving outer-join
             * scans above/beside them still execute first. */
            return false;
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* f = static_cast<const LogicalFilter*>(op);
            if (HasContradictoryConjuncts(f->expressions)) {
                return true;
            }
            return !f->children.empty() && SubtreeIsPullUpEmpty(f->children[0].get());
        }
        case LogicalOperatorType::LOGICAL_GET:
            return HasContradictoryConjuncts(static_cast<const LogicalGet*>(op)->filters);
        case LogicalOperatorType::LOGICAL_VALUES:
            return static_cast<const LogicalValues*>(op)->rows.empty();
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return !op->children.empty() && SubtreeIsPullUpEmpty(op->children[0].get());
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return op->children.size() == 2 &&
                   (SubtreeIsPullUpEmpty(op->children[0].get()) ||
                    SubtreeIsPullUpEmpty(op->children[1].get()));
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->children.size() != 2) {
                return false;
            }
            if (j->join_type == JOIN_INNER && HasContradictoryConjuncts(j->conditions)) {
                return true;
            }
            const bool l_empty = SubtreeIsPullUpEmpty(j->children[0].get());
            const bool r_empty = SubtreeIsPullUpEmpty(j->children[1].get());
            if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) {
                return l_empty || r_empty;
            }
            if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
                j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE) {
                return l_empty;
            }
            if (j->join_type == JOIN_RIGHT) {
                return r_empty;
            }
            if (j->join_type == JOIN_FULL) {
                return l_empty && r_empty;
            }
            return false;
        }
        default:
            return false;
    }
}

bool SubtreeIsPlanTimePullUpEmpty(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_DISTINCT:
            return false;
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* f = static_cast<const LogicalFilter*>(op);
            if (ExprListHasConstFalseOrNull(f->expressions)) {
                return true;
            }
            return !f->children.empty() && SubtreeIsPlanTimePullUpEmpty(f->children[0].get());
        }
        case LogicalOperatorType::LOGICAL_GET:
            return ExprListHasConstFalseOrNull(static_cast<const LogicalGet*>(op)->filters);
        case LogicalOperatorType::LOGICAL_VALUES:
            return static_cast<const LogicalValues*>(op)->rows.empty();
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return !op->children.empty() && SubtreeIsPlanTimePullUpEmpty(op->children[0].get());
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return op->children.size() == 2 &&
                   (SubtreeIsPlanTimePullUpEmpty(op->children[0].get()) ||
                    SubtreeIsPlanTimePullUpEmpty(op->children[1].get()));
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->children.size() != 2) {
                return false;
            }
            if (j->join_type == JOIN_INNER && ExprListHasConstFalseOrNull(j->conditions)) {
                return true;
            }
            const bool l_empty = SubtreeIsPlanTimePullUpEmpty(j->children[0].get());
            const bool r_empty = SubtreeIsPlanTimePullUpEmpty(j->children[1].get());
            if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) {
                return l_empty || r_empty;
            }
            if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
                j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE) {
                return l_empty;
            }
            if (j->join_type == JOIN_RIGHT) {
                return r_empty;
            }
            if (j->join_type == JOIN_FULL) {
                return l_empty && r_empty;
            }
            return false;
        }
        default:
            return false;
    }
}

bool SubtreeBlocksSubqueryPullup(const LogicalOperator* sub) noexcept {
    while (sub != nullptr) {
        switch (sub->type) {
            case LogicalOperatorType::LOGICAL_LIMIT:
            case LogicalOperatorType::LOGICAL_WINDOW:
            case LogicalOperatorType::LOGICAL_DISTINCT:
            case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
            case LogicalOperatorType::LOGICAL_SET_OPERATION:
            case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
            case LogicalOperatorType::LOGICAL_VALUES:
            case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
                return true;
            case LogicalOperatorType::LOGICAL_PROJECTION:
            case LogicalOperatorType::LOGICAL_FILTER:
            case LogicalOperatorType::LOGICAL_ORDER:
                if (sub->children.size() == 1 && sub->children[0] != nullptr) {
                    sub = sub->children[0].get();
                    continue;
                }
                return false;
            default:
                return false;
        }
    }
    return false;
}

bool IsBoundedPureScalarFilterExpr(const Expression* expr, size_t& budget) noexcept {
    if (!expr || budget == 0) {
        return false;
    }
    --budget;
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF:
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
            return true;
        case ExpressionType::BOUND_CAST:
            return IsBoundedPureScalarFilterExpr(
                static_cast<const BoundCastExpression*>(expr)->child.get(), budget);
        case ExpressionType::BOUND_CONJUNCTION: {
            for (const auto& ch : static_cast<const BoundConjunctionExpression*>(expr)->children) {
                if (!IsBoundedPureScalarFilterExpr(ch.get(), budget)) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!IsBoundedPureScalarFilterExpr(chk.when_expr.get(), budget) ||
                    !IsBoundedPureScalarFilterExpr(chk.then_expr.get(), budget)) {
                    return false;
                }
            }
            return !c->else_expr || IsBoundedPureScalarFilterExpr(c->else_expr.get(), budget);
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->winref != 0 || fn->filter_expr != nullptr) {
                return false;
            }
            for (const auto& ch : fn->children) {
                if (!IsBoundedPureScalarFilterExpr(ch.get(), budget)) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool CanRewritePulledUpSingleOrConstFilter(
    const Expression* expr,
    const std::map<std::pair<size_t, size_t>, Expression*>& replacements,
    size_t& budget) noexcept {
    if (!expr || budget == 0) {
        return false;
    }
    --budget;
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            auto it = replacements.find(
                {col->binding.table_index.index, col->binding.column_index.index});
            if (it == replacements.end()) {
                return true;
            }
            size_t rep_budget = 64;
            return IsBoundedPureScalarFilterExpr(it->second, rep_budget);
        }
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
            return true;
        case ExpressionType::BOUND_CAST:
            return CanRewritePulledUpSingleOrConstFilter(
                static_cast<const BoundCastExpression*>(expr)->child.get(), replacements, budget);
        case ExpressionType::BOUND_CONJUNCTION: {
            for (const auto& ch : static_cast<const BoundConjunctionExpression*>(expr)->children) {
                if (!CanRewritePulledUpSingleOrConstFilter(ch.get(), replacements, budget)) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!CanRewritePulledUpSingleOrConstFilter(chk.when_expr.get(), replacements, budget) ||
                    !CanRewritePulledUpSingleOrConstFilter(chk.then_expr.get(), replacements, budget)) {
                    return false;
                }
            }
            return !c->else_expr ||
                   CanRewritePulledUpSingleOrConstFilter(c->else_expr.get(), replacements, budget);
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->winref != 0 || fn->filter_expr != nullptr) {
                return false;
            }
            for (const auto& ch : fn->children) {
                if (!CanRewritePulledUpSingleOrConstFilter(ch.get(), replacements, budget)) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool IsDummyRootedGateSubtree(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    if (op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        const auto* proj = static_cast<const LogicalProjection*>(op);
        if (proj->output_names.size() == 1 && proj->output_names[0] == "__yaap_onetime_gate") {
            return true;
        }
    }
    const LogicalOperator* cur = op;
    while (cur != nullptr) {
        switch (cur->type) {
            case LogicalOperatorType::LOGICAL_DUMMY:
                return true;
            case LogicalOperatorType::LOGICAL_FILTER:
            case LogicalOperatorType::LOGICAL_PROJECTION:
                if (cur->children.size() != 1 || !cur->children[0]) {
                    return false;
                }
                cur = cur->children[0].get();
                continue;
            case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
            case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
            case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
                const auto* j = static_cast<const LogicalComparisonJoin*>(cur);
                if ((j->join_type == JOIN_SINGLE || j->join_type == JOIN_SEMI ||
                     j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK) &&
                    cur->children.size() == 2 && cur->children[0]) {
                    cur = cur->children[0].get();
                    continue;
                }
                return false;
            }
            default:
                return false;
        }
    }
    return false;
}

size_t FindMaxTableIndexInPlan(const LogicalOperator* op) {
    if (!op) {
        return 0;
    }
    size_t best = 0;
    std::set<size_t> out_tables;
    CollectOutputTables(const_cast<LogicalOperator*>(op), out_tables);
    for (size_t t : out_tables) {
        if (t != std::numeric_limits<size_t>::max() && t > best) {
            best = t;
        }
    }
    auto bump = [&](TableIndex ti) {
        if (ti.index != std::numeric_limits<size_t>::max() && ti.index > best) {
            best = ti.index;
        }
    };
    auto scan_expr = [&](auto&& self, const Expression* e) -> void {
        if (!e) return;
        switch (e->type) {
            case ExpressionType::BOUND_COLUMN_REF:
                bump(static_cast<const BoundColumnRefExpression*>(e)->binding.table_index);
                return;
            case ExpressionType::BOUND_FUNCTION: {
                const auto* fn = static_cast<const BoundFunctionExpression*>(e);
                for (const auto& ch : fn->children) self(self, ch.get());
                self(self, fn->filter_expr.get());
                return;
            }
            case ExpressionType::BOUND_AGGREGATE: {
                const auto* agg = static_cast<const BoundAggregateExpression*>(e);
                for (const auto& ch : agg->children) self(self, ch.get());
                self(self, agg->filter_expr.get());
                for (const auto& ok : agg->order_by) self(self, ok.expr.get());
                for (const auto& da : agg->direct_args) self(self, da.get());
                return;
            }
            case ExpressionType::BOUND_CONJUNCTION:
                for (const auto& ch : static_cast<const BoundConjunctionExpression*>(e)->children) {
                    self(self, ch.get());
                }
                return;
            case ExpressionType::BOUND_CASE: {
                const auto* c = static_cast<const BoundCaseExpression*>(e);
                for (const auto& chk : c->case_checks) {
                    self(self, chk.when_expr.get());
                    self(self, chk.then_expr.get());
                }
                self(self, c->else_expr.get());
                return;
            }
            case ExpressionType::BOUND_CAST:
                self(self, static_cast<const BoundCastExpression*>(e)->child.get());
                return;
            default:
                return;
        }
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            for (const auto& e : static_cast<const LogicalGet*>(op)->filters) scan_expr(scan_expr, e.get());
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            for (const auto& e : static_cast<const LogicalFilter*>(op)->expressions) {
                scan_expr(scan_expr, e.get());
            }
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            for (const auto& e : static_cast<const LogicalProjection*>(op)->expressions) scan_expr(scan_expr, e.get());
            break;
        case LogicalOperatorType::LOGICAL_DUMMY:
            bump(static_cast<const LogicalDummyScan*>(op)->table_index);
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* a = static_cast<const LogicalAggregate*>(op);
            bump(a->group_index);
            bump(a->aggregate_index);
            for (const auto& e : a->groups) scan_expr(scan_expr, e.get());
            for (const auto& e : a->expressions) scan_expr(scan_expr, e.get());
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->has_mark_index) bump(j->mark_index);
            for (const auto& e : j->conditions) scan_expr(scan_expr, e.get());
            break;
        }
        default:
            break;
    }
    for (const auto& ch : op->children) {
        best = std::max(best, FindMaxTableIndexInPlan(ch.get()));
    }
    return best;
}

void ForceSubtreeScansEmptyIfSafe(LogicalOperator* op,
                                  bool from_runtime_contradiction = false) {
    if (!op) {
        return;
    }
    if (SubtreeIsPullUpEmpty(op)) {
        ForceSubtreeScansEmpty(op, /*preserve_limit_barrier=*/false,
                               /*clear_onetime_gates=*/false, from_runtime_contradiction);
    } else if (IsSubplanGuaranteedNonThrowing(op)) {
        ForceSubtreeScansEmpty(op, /*preserve_limit_barrier=*/true,
                               /*clear_onetime_gates=*/false, from_runtime_contradiction);
    }
}

bool TryExtractBranchOutputs(const LogicalOperator* branch,
                             size_t expected_cols,
                             std::vector<ColumnBinding>& out_bindings,
                             std::vector<std::string>& out_names,
                             std::vector<core::LogicalType>* out_types = nullptr) {
    out_bindings.clear();
    out_names.clear();
    if (out_types != nullptr) {
        out_types->clear();
    }
    while (branch) {
        switch (branch->type) {
            case LogicalOperatorType::LOGICAL_FILTER:
            case LogicalOperatorType::LOGICAL_ORDER:
            case LogicalOperatorType::LOGICAL_DISTINCT:
            case LogicalOperatorType::LOGICAL_LIMIT:
            case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
                if (branch->children.size() != 1) {
                    return false;
                }
                branch = branch->children[0].get();
                continue;
            case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
                if (branch->children.size() != 2) {
                    return false;
                }
                branch = branch->children[1].get();
                continue;
            case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
                if (branch->children.size() != 3) {
                    return false;
                }
                branch = branch->children[2].get();
                continue;
            case LogicalOperatorType::LOGICAL_PROJECTION: {
                const auto* proj = static_cast<const LogicalProjection*>(branch);
                if (proj->expressions.size() != expected_cols) {
                    return false;
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                if (out_types != nullptr) {
                    out_types->reserve(expected_cols);
                }
                for (size_t i = 0; i < expected_cols; ++i) {
                    out_bindings.push_back(ColumnBinding{proj->table_index, ProjectionIndex{i}});
                    out_names.push_back(i < proj->output_names.size() ? proj->output_names[i]
                                                                      : "col" + std::to_string(i + 1));
                    if (out_types != nullptr) {
                        out_types->push_back(proj->expressions[i]
                                                 ? proj->expressions[i]->return_type
                                                 : core::LogicalType::Invalid());
                    }
                }
                return true;
            }
            case LogicalOperatorType::LOGICAL_SET_OPERATION: {
                const auto* sub = static_cast<const LogicalSetOperation*>(branch);
                if (sub->output_names.size() != expected_cols) {
                    return false;
                }
                if (out_types != nullptr) {
                    if (!sub->children.empty() && sub->children[0] != nullptr) {
                        std::vector<ColumnBinding> sub_bindings;
                        std::vector<std::string> sub_names;
                        if (!TryExtractBranchOutputs(
                                sub->children[0].get(), expected_cols, sub_bindings, sub_names, out_types) ||
                            out_types->size() != expected_cols) {
                            out_types->assign(expected_cols, core::LogicalType::Invalid());
                        }
                    } else {
                        out_types->assign(expected_cols, core::LogicalType::Invalid());
                    }
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                for (size_t i = 0; i < expected_cols; ++i) {
                    out_bindings.push_back(ColumnBinding{sub->table_index, ProjectionIndex{i}});
                    out_names.push_back(sub->output_names[i]);
                }
                return true;
            }
            case LogicalOperatorType::LOGICAL_CTE_REF: {
                const auto* cte_ref = static_cast<const LogicalCTERef*>(branch);
                if (cte_ref->output_names.size() != expected_cols) {
                    return false;
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                if (out_types != nullptr) {
                    out_types->reserve(expected_cols);
                }
                for (size_t i = 0; i < expected_cols; ++i) {
                    out_bindings.push_back(ColumnBinding{cte_ref->table_index, ProjectionIndex{i}});
                    out_names.push_back(cte_ref->output_names[i]);
                    if (out_types != nullptr) {
                        out_types->push_back(i < cte_ref->output_types.size()
                                                 ? cte_ref->output_types[i].logical_type
                                                 : core::LogicalType::Invalid());
                    }
                }
                return true;
            }
            case LogicalOperatorType::LOGICAL_GET: {
                const auto* get = static_cast<const LogicalGet*>(branch);
                if (get->projected_columns.size() != expected_cols) {
                    return false;
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                if (out_types != nullptr) {
                    out_types->reserve(expected_cols);
                }
                for (size_t i = 0; i < expected_cols; ++i) {
                    auto proj_idx = get->projected_columns[i];
                    out_bindings.push_back(ColumnBinding{get->table_index, proj_idx});
                    out_names.push_back(proj_idx.index < get->output_names.size()
                                            ? get->output_names[proj_idx.index]
                                            : "col" + std::to_string(i + 1));
                    if (out_types != nullptr) {
                        out_types->push_back(proj_idx.index < get->output_types.size()
                                                 ? get->output_types[proj_idx.index].logical_type
                                                 : core::LogicalType::Invalid());
                    }
                }
                return true;
            }
            case LogicalOperatorType::LOGICAL_VALUES: {
                const auto* values = static_cast<const LogicalValues*>(branch);
                const size_t n_cols = values->projected_columns.empty()
                    ? values->output_types.size()
                    : values->projected_columns.size();
                if (n_cols != expected_cols) {
                    return false;
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                if (out_types != nullptr) {
                    out_types->reserve(expected_cols);
                }
                for (size_t i = 0; i < expected_cols; ++i) {
                    auto proj_idx = values->projected_columns.empty()
                        ? ProjectionIndex{i}
                        : values->projected_columns[i];
                    out_bindings.push_back(ColumnBinding{values->table_index, proj_idx});
                    out_names.push_back(proj_idx.index < values->output_names.size()
                                            ? values->output_names[proj_idx.index]
                                            : "column" + std::to_string(i + 1));
                    if (out_types != nullptr) {
                        out_types->push_back(proj_idx.index < values->output_types.size()
                                                 ? values->output_types[proj_idx.index].logical_type
                                                 : core::LogicalType::Invalid());
                    }
                }
                return true;
            }
            default:
                return false;
        }
    }
    return false;
}

bool IsBranchStaticallyFalse(const LogicalOperator* branch,
                             const std::vector<std::unique_ptr<Expression>>& branch_filters) {
    if (!branch || branch_filters.empty()) {
        return false;
    }
    for (const auto& f : branch_filters) {
        if (IsExpressionStaticallyFalse(f.get())) {
            return true;
        }
    }
    while (branch) {
        if (branch->type == LogicalOperatorType::LOGICAL_FILTER ||
            branch->type == LogicalOperatorType::LOGICAL_ORDER ||
            branch->type == LogicalOperatorType::LOGICAL_DISTINCT ||
            branch->type == LogicalOperatorType::LOGICAL_LIMIT ||
            branch->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS) {
            if (branch->children.size() != 1) {
                return false;
            }
            branch = branch->children[0].get();
            continue;
        }
        if (branch->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) {
            if (branch->children.size() != 2) {
                return false;
            }
            branch = branch->children[1].get();
            continue;
        }
        if (branch->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE) {
            if (branch->children.size() != 3) {
                return false;
            }
            branch = branch->children[2].get();
            continue;
        }
        break;
    }
    if (!branch) {
        return false;
    }
    if (branch->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        const auto* proj = static_cast<const LogicalProjection*>(branch);
        std::map<std::pair<size_t, size_t>, Expression*> replacements;
        for (size_t i = 0; i < proj->expressions.size(); ++i) {
            replacements.emplace(std::make_pair(proj->table_index.index, i), proj->expressions[i].get());
        }
        for (const auto& f : branch_filters) {
            if (CanRewriteProjectionFilter(f.get(), replacements)) {
                auto rewritten = CloneExpressionWithExpressionReplacements(f.get(), replacements);
                if (IsExpressionStaticallyFalse(rewritten.get())) {
                    return true;
                }
            }
        }
        return false;
    }
    if (branch->type == LogicalOperatorType::LOGICAL_SET_OPERATION) {
        const auto* sub = static_cast<const LogicalSetOperation*>(branch);
        if (sub->setop_type != SetOperationType::UNION || !sub->all ||
            sub->children.size() != 2 || !sub->children[0] || !sub->children[1]) {
            return false;
        }
        const size_t ncols = sub->output_names.size();
        for (size_t b = 0; b < 2; ++b) {
            std::vector<ColumnBinding> child_bindings;
            std::vector<std::string> child_names;
            std::vector<core::LogicalType> child_types;
            if (!TryExtractBranchOutputs(sub->children[b].get(), ncols, child_bindings, child_names, &child_types)) {
                return false;
            }
            std::vector<std::unique_ptr<BoundColumnRefExpression>> refs;
            std::map<std::pair<size_t, size_t>, Expression*> replacements;
            refs.reserve(ncols);
            for (size_t i = 0; i < ncols; ++i) {
                refs.push_back(std::make_unique<BoundColumnRefExpression>(
                    child_bindings[i],
                    "setop_branch",
                    child_names[i],
                    i < child_types.size() ? child_types[i] : core::LogicalType::Invalid()));
                replacements.emplace(std::make_pair(sub->table_index.index, i), refs.back().get());
            }
            std::vector<std::unique_ptr<Expression>> child_filters;
            child_filters.reserve(branch_filters.size());
            for (const auto& f : branch_filters) {
                child_filters.push_back(CloneExpressionWithExpressionReplacements(f.get(), replacements));
            }
            if (!IsBranchStaticallyFalse(sub->children[b].get(), child_filters)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

void SplitFiltersByChildTables(std::vector<std::unique_ptr<Expression>>& expressions,
                               const std::set<size_t>& left_tables,
                               const std::set<size_t>& right_tables,
                               bool route_non_left_to_right,
                               std::vector<std::unique_ptr<Expression>>& keep_filters,
                               std::vector<std::unique_ptr<Expression>>& left_filters,
                               std::vector<std::unique_ptr<Expression>>& right_filters) {
    for (auto& expression : expressions) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);

        if (!referenced_tables.empty() && IsSubset(referenced_tables, left_tables)) {
            left_filters.push_back(std::move(expression));
        } else if (!referenced_tables.empty() && IsSubset(referenced_tables, right_tables)) {
            right_filters.push_back(std::move(expression));
        } else if (route_non_left_to_right && !referenced_tables.empty()) {
            bool references_left = false;
            for (auto table_index : referenced_tables) {
                if (left_tables.find(table_index) != left_tables.end()) {
                    references_left = true;
                    break;
                }
            }
            if (!references_left) {
                right_filters.push_back(std::move(expression));
            } else {
                keep_filters.push_back(std::move(expression));
            }
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }
}

std::unique_ptr<LogicalOperator> MakeCrossProductNode(std::unique_ptr<LogicalOperator> left,
                                                      std::unique_ptr<LogicalOperator> right) {
    auto cross_product = std::make_unique<LogicalCrossProduct>();
    cross_product->children.push_back(std::move(left));
    cross_product->children.push_back(std::move(right));
    cross_product->estimated_cardinality =
        cross_product->children[0]->estimated_cardinality * cross_product->children[1]->estimated_cardinality;
    return cross_product;
}

struct JoinConditionPushPolicy {
    bool push_left = false;
    bool push_right = false;
    bool convert_empty_inner_join = false;
};

JoinConditionPushPolicy GetJoinConditionPushPolicy(const LogicalOperator& join_plan) {
    if (join_plan.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        join_plan.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        auto& dep = static_cast<const LogicalComparisonJoin&>(join_plan);
        if (dep.join_type == JOIN_MARK && dep.null_aware_mark) {
            return {false, false, false};
        }
        return {false, true, false};
    }
    if (join_plan.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return {};
    }

    auto& join = static_cast<const LogicalComparisonJoin&>(join_plan);
    switch (join.join_type) {
        case JOIN_INNER:
            return {true, true, true};
        case JOIN_LEFT:
            /* Right-only ON predicates can be applied before the join without
             * removing preserved left rows. Left-only predicates must stay in
             * ON so those rows still receive null-extended output. */
            return {false, true, false};
        case JOIN_RIGHT:
            /* Symmetric rule for RIGHT OUTER JOIN. */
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

void CollectKnownOutputConstants(const LogicalOperator* op,
                                 std::map<std::pair<size_t, size_t>, const BoundConstantExpression*>& out) {
    if (!op) {
        return;
    }
    auto scan_exprs = [&](const std::vector<std::unique_ptr<Expression>>& exprs) {
        std::function<void(const Expression*)> visit = [&](const Expression* e) {
            if (!e) return;
            if (e->type == ExpressionType::BOUND_CONJUNCTION) {
                const auto* conj = static_cast<const BoundConjunctionExpression*>(e);
                if (conj->conjunction_kind == ConjunctionKind::AND) {
                    for (const auto& ch : conj->children) visit(ch.get());
                }
                return;
            }
            if (e->type != ExpressionType::BOUND_FUNCTION) return;
            const auto* fn = static_cast<const BoundFunctionExpression*>(e);
            if (fn->function_name != "=" || fn->children.size() != 2) return;
            const BoundColumnRefExpression* col = nullptr;
            const BoundConstantExpression* con = nullptr;
            if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF) {
                col = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
                con = UnwrapConstantExpr(fn->children[1].get());
            } else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF) {
                col = static_cast<const BoundColumnRefExpression*>(fn->children[1].get());
                con = UnwrapConstantExpr(fn->children[0].get());
            }
            if (col && con && !con->IsNull() && !IsParamConstant(con)) {
                out[{col->binding.table_index.index, col->binding.column_index.index}] = con;
            }
        };
        for (const auto& expr : exprs) visit(expr.get());
    };

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            const auto* get = static_cast<const LogicalGet*>(op);
            scan_exprs(get->filters);
            return;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* f = static_cast<const LogicalFilter*>(op);
            if (!f->children.empty()) CollectKnownOutputConstants(f->children[0].get(), out);
            scan_exprs(f->expressions);
            return;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            const auto* proj = static_cast<const LogicalProjection*>(op);
            if (!proj->children.empty()) CollectKnownOutputConstants(proj->children[0].get(), out);
            for (size_t i = 0; i < proj->expressions.size(); ++i) {
                const Expression* pe = proj->expressions[i].get();
                if (!pe) continue;
                if (pe->type == ExpressionType::BOUND_CONSTANT) {
                    const auto* con = static_cast<const BoundConstantExpression*>(pe);
                    if (!con->IsNull() && !IsParamConstant(con)) {
                        out[{proj->table_index.index, i}] = con;
                    }
                } else if (pe->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* ref = static_cast<const BoundColumnRefExpression*>(pe);
                    auto it = out.find({ref->binding.table_index.index, ref->binding.column_index.index});
                    if (it != out.end()) {
                        out[{proj->table_index.index, i}] = it->second;
                    }
                }
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            if (!agg->children.empty()) CollectKnownOutputConstants(agg->children[0].get(), out);
            for (size_t i = 0; i < agg->groups.size(); ++i) {
                const Expression* ge = agg->groups[i].get();
                if (ge && ge->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* ref = static_cast<const BoundColumnRefExpression*>(ge);
                    auto it = out.find({ref->binding.table_index.index, ref->binding.column_index.index});
                    if (it != out.end()) {
                        out[{agg->group_index.index, i}] = it->second;
                    }
                }
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->children.size() == 2) {
                if (j->join_type == JOIN_INNER) {
                    CollectKnownOutputConstants(j->children[0].get(), out);
                    CollectKnownOutputConstants(j->children[1].get(), out);
                } else if (j->join_type == JOIN_RIGHT) {
                    CollectKnownOutputConstants(j->children[1].get(), out);
                } else if (j->join_type != JOIN_FULL) {
                    CollectKnownOutputConstants(j->children[0].get(), out);
                }
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
            for (const auto& ch : op->children) CollectKnownOutputConstants(ch.get(), out);
            return;
        }
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
        case LogicalOperatorType::LOGICAL_WINDOW: {
            if (!op->children.empty()) CollectKnownOutputConstants(op->children[0].get(), out);
            return;
        }
        default:
            return;
    }
}

std::unique_ptr<Expression> TryDeriveRightFilterFromLeftConstant(
    const BoundFunctionExpression* fn,
    const std::map<std::pair<size_t, size_t>, const BoundConstantExpression*>& left_const_eqs,
    const std::set<size_t>& right_tables,
    const std::map<std::pair<size_t, size_t>, const BoundConstantExpression*>* right_const_eqs = nullptr) {
    if (!fn || fn->function_name != "=" || fn->children.size() != 2 ||
        !fn->children[0] || !fn->children[1] ||
        fn->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
        fn->children[1]->type != ExpressionType::BOUND_COLUMN_REF) {
        return nullptr;
    }
    if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic) {
        return nullptr;
    }
    const auto* c0 = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
    const auto* c1 = static_cast<const BoundColumnRefExpression*>(fn->children[1].get());
    const BoundColumnRefExpression* lcol = nullptr;
    const BoundColumnRefExpression* rcol = nullptr;
    const BoundConstantExpression* con = nullptr;
    bool left_on_lhs = false;
    auto it0 = left_const_eqs.find({c0->binding.table_index.index, c0->binding.column_index.index});
    if (it0 != left_const_eqs.end() && right_tables.count(c1->binding.table_index.index)) {
        lcol = c0;
        rcol = c1;
        con = it0->second;
        left_on_lhs = true;
    } else {
        auto it1 = left_const_eqs.find({c1->binding.table_index.index, c1->binding.column_index.index});
        if (it1 != left_const_eqs.end() && right_tables.count(c0->binding.table_index.index)) {
            lcol = c1;
            rcol = c0;
            con = it1->second;
            left_on_lhs = false;
        }
    }
    if (!lcol || !rcol || !con) {
        return nullptr;
    }
    std::unique_ptr<BoundConstantExpression> typed_con;
    if (con->return_type == lcol->return_type &&
        con->return_type.StoragePhysicalType() == lcol->return_type.StoragePhysicalType() &&
        con->return_type.TrimsTrailingSpaces() == lcol->return_type.TrimsTrailingSpaces()) {
        typed_con = con->Clone();
    } else if (con->return_type.IsIntegral() && lcol->return_type.IsIntegral() &&
               con->return_type.id != core::LogicalTypeId::BOOLEAN &&
               lcol->return_type.id != core::LogicalTypeId::BOOLEAN) {
        int64_t iv = 0;
        if (!TryParseStrictInt64(con->Text(), iv)) {
            return nullptr;
        }
        if (lcol->return_type.id == core::LogicalTypeId::BIGINT) {
            typed_con = std::make_unique<BoundConstantExpression>(core::Value::Bigint(iv));
        } else if (lcol->return_type.id == core::LogicalTypeId::INTEGER &&
                   iv >= std::numeric_limits<int32_t>::min() &&
                   iv <= std::numeric_limits<int32_t>::max()) {
            typed_con = std::make_unique<BoundConstantExpression>(core::Value::Integer(static_cast<int32_t>(iv)));
        } else if (lcol->return_type.id == core::LogicalTypeId::SMALLINT &&
                   iv >= std::numeric_limits<int16_t>::min() &&
                   iv <= std::numeric_limits<int16_t>::max()) {
            typed_con = std::make_unique<BoundConstantExpression>(core::Value::Smallint(static_cast<int16_t>(iv)));
        } else {
            return nullptr;
        }
    } else {
        return nullptr;
    }
    if (lcol->return_type.IsStringLike() && !lcol->return_type.SupportsByteHashEq()) {
        return nullptr;
    }
    if (right_const_eqs != nullptr) {
        auto rit = right_const_eqs->find({rcol->binding.table_index.index, rcol->binding.column_index.index});
        if (rit != right_const_eqs->end() && rit->second &&
            rit->second->return_type == con->return_type &&
            rit->second->Text() == con->Text()) {
            return nullptr;
        }
    }
    auto derived = fn->CloneHeader();
    auto rref = std::make_unique<BoundColumnRefExpression>(
        rcol->binding, rcol->table_name, rcol->column_name, rcol->return_type);
    if (left_on_lhs) {
        derived->children.push_back(std::move(typed_con));
        derived->children.push_back(std::move(rref));
    } else {
        derived->children.push_back(std::move(rref));
        derived->children.push_back(std::move(typed_con));
    }
    return derived;
}

std::unique_ptr<LogicalOperator> PushJoinConditionFilters(FilterPushdown& rewriter,
                                                          std::unique_ptr<LogicalOperator> join_plan) {
    if (!join_plan ||
        (join_plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
         join_plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
         join_plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN)) {
        return join_plan;
    }

    auto* join = static_cast<LogicalComparisonJoin*>(join_plan.get());
    SplitConjunctionList(join->conditions);

    std::set<size_t> left_tables;
    std::set<size_t> right_tables;
    CollectOutputTables(join->children[0].get(), left_tables);
    CollectOutputTables(join->children[1].get(), right_tables);

    std::vector<std::unique_ptr<Expression>> keep_conditions;
    std::vector<std::unique_ptr<Expression>> left_filters;
    std::vector<std::unique_ptr<Expression>> right_filters;

    auto push_policy = GetJoinConditionPushPolicy(*join_plan);
    auto* comparison_join = static_cast<LogicalComparisonJoin*>(join_plan.get());
    const bool route_non_left_to_right =
        push_policy.push_right &&
        (comparison_join->join_type == JOIN_SEMI || comparison_join->join_type == JOIN_ANTI);
    SplitFiltersByChildTables(join->conditions, left_tables, right_tables, route_non_left_to_right,
                              keep_conditions, left_filters, right_filters);

    if (push_policy.push_left && !left_filters.empty()) {
        join->children[0] = rewriter.Optimize(MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
    } else {
        for (auto& expression : left_filters) {
            keep_conditions.push_back(std::move(expression));
        }
    }

    if ((comparison_join->join_type == JOIN_INNER ||
         comparison_join->join_type == JOIN_LEFT ||
         comparison_join->join_type == JOIN_SEMI ||
         comparison_join->join_type == JOIN_ANTI) &&
        join->children.size() == 2 && join->children[0] && join->children[1]) {
        std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> left_const_eqs;
        CollectKnownOutputConstants(join->children[0].get(), left_const_eqs);
        if (!left_const_eqs.empty()) {
            std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> right_const_eqs;
            CollectKnownOutputConstants(join->children[1].get(), right_const_eqs);
            for (const auto& cond : keep_conditions) {
                if (!cond || cond->type != ExpressionType::BOUND_FUNCTION) continue;
                const auto* fn = static_cast<const BoundFunctionExpression*>(cond.get());
                if (auto derived = TryDeriveRightFilterFromLeftConstant(
                        fn, left_const_eqs, right_tables, &right_const_eqs)) {
                    right_filters.push_back(std::move(derived));
                }
            }
        }
    }

    if (push_policy.push_right && !right_filters.empty()) {
        join->children[1] = rewriter.Optimize(MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
    } else {
        for (auto& expression : right_filters) {
            keep_conditions.push_back(std::move(expression));
        }
    }

    join->conditions = std::move(keep_conditions);
    if (push_policy.convert_empty_inner_join && join->conditions.empty()) {
        return MakeCrossProductNode(std::move(join->children[0]), std::move(join->children[1]));
    }
    return join_plan;
}

} // namespace

OptimizerPass FilterPushdown::Pass() const {
    return OptimizerPass::FILTER_PUSHDOWN;
}

void FilterPushdown::SplitConjunctions(std::vector<std::unique_ptr<Expression>>& expressions) {
    SplitConjunctionList(expressions);
}

void FilterPushdown::CheckMarkToSemi(LogicalOperator* plan, std::set<size_t> table_bindings) {
    DisableMarkJoinConversionForConsumedMarkers(plan, std::move(table_bindings));
}

std::unique_ptr<LogicalOperator> FilterPushdown::PushIntoCrossProduct(std::unique_ptr<LogicalOperator> filter_plan) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctions(filter->expressions);

    auto cross_product = std::move(filter_plan->children[0]);
    auto* cross = static_cast<LogicalCrossProduct*>(cross_product.get());

    std::set<size_t> left_tables;
    std::set<size_t> right_tables;
    CollectOutputTables(cross->children[0].get(), left_tables);
    CollectOutputTables(cross->children[1].get(), right_tables);

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> left_filters;
    std::vector<std::unique_ptr<Expression>> right_filters;
    SplitFiltersByChildTables(filter->expressions, left_tables, right_tables, false,
                              keep_filters, left_filters, right_filters);

    if (!left_filters.empty()) {
        cross->children[0] = Rewrite(MakeFilterNode(std::move(cross->children[0]), std::move(left_filters)));
    }
    if (!right_filters.empty()) {
        cross->children[1] = Rewrite(MakeFilterNode(std::move(cross->children[1]), std::move(right_filters)));
    }

    if (!keep_filters.empty() && cross->children.size() == 2 && cross->children[0] && cross->children[1]) {
        std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> left_const_eqs;
        std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> right_const_eqs;
        CollectKnownOutputConstants(cross->children[0].get(), left_const_eqs);
        CollectKnownOutputConstants(cross->children[1].get(), right_const_eqs);

        std::vector<std::unique_ptr<Expression>> derived_right_filters;
        std::vector<std::unique_ptr<Expression>> derived_left_filters;
        for (const auto& cond : keep_filters) {
            if (!cond || cond->type != ExpressionType::BOUND_FUNCTION) continue;
            const auto* fn = static_cast<const BoundFunctionExpression*>(cond.get());
            if (!left_const_eqs.empty()) {
                if (auto derived = TryDeriveRightFilterFromLeftConstant(
                        fn, left_const_eqs, right_tables, &right_const_eqs)) {
                    derived_right_filters.push_back(std::move(derived));
                }
            }
            if (!right_const_eqs.empty()) {
                if (auto derived = TryDeriveRightFilterFromLeftConstant(
                        fn, right_const_eqs, left_tables, &left_const_eqs)) {
                    derived_left_filters.push_back(std::move(derived));
                }
            }
        }
        if (!derived_left_filters.empty()) {
            cross->children[0] = Rewrite(MakeFilterNode(std::move(cross->children[0]), std::move(derived_left_filters)));
        }
        if (!derived_right_filters.empty()) {
            cross->children[1] = Rewrite(MakeFilterNode(std::move(cross->children[1]), std::move(derived_right_filters)));
        }
    }

    if (keep_filters.empty()) {
        cross_product->estimated_cardinality =
            cross_product->children[0]->estimated_cardinality * cross_product->children[1]->estimated_cardinality;
        return cross_product;
    }
    return MakeFilterNode(std::move(cross_product), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> FilterPushdown::PushIntoProjection(std::unique_ptr<LogicalOperator> filter_plan) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctions(filter->expressions);

    auto projection_plan = std::move(filter_plan->children[0]);
    auto* projection = static_cast<LogicalProjection*>(projection_plan.get());
    if (projection->children.size() != 1 || !projection->children[0] ||
        (projection->preserve_throwing_expressions &&
         projection->output_names.size() == 1 &&
         projection->output_names[0] == "__yaap_onetime_gate")) {
        return MakeFilterNode(std::move(projection_plan), std::move(filter->expressions));
    }

    auto has_any_delim_get = [](auto&& self, const LogicalOperator* op) -> bool {
        if (!op) return false;
        if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET) return true;
        for (const auto& ch : op->children) {
            if (self(self, ch.get())) return true;
        }
        return false;
    };
    auto is_uncorr_single_link = [&](const LogicalOperator* op) -> bool {
        if (!op || op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
            op->children.size() != 2 || !op->children[0] || !op->children[1]) {
            return false;
        }
        const auto* sj = static_cast<const LogicalComparisonJoin*>(op);
        return sj->join_type == JOIN_SINGLE &&
               !sj->dependent &&
               !sj->has_mark_index &&
               sj->conditions.empty() &&
               !has_any_delim_get(has_any_delim_get, sj->children[1].get());
    };
    std::set<size_t> chain_single_tables;
    const LogicalOperator* cursor = projection->children[0].get();
    bool has_single_chain = false;
    while (is_uncorr_single_link(cursor)) {
        has_single_chain = true;
        CollectOutputTables(cursor->children[1].get(), chain_single_tables);
        cursor = cursor->children[0].get();
    }
    const bool can_extract_pulled_up_gate =
        cursor != nullptr &&
        !IsDummyRootedGateSubtree(cursor) &&
        !SubtreeBlocksSubqueryPullup(cursor);

    std::map<std::pair<size_t, size_t>, Expression*> replacements;
    for (size_t i = 0; i < projection->expressions.size(); ++i) {
        replacements.emplace(std::make_pair(projection->table_index.index, i), projection->expressions[i].get());
    }

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> push_filters;
    std::vector<std::unique_ptr<Expression>> zero_table_gate_filters;
    for (auto& expression : filter->expressions) {
        if (CanRewriteProjectionFilter(expression.get(), replacements)) {
            auto rewritten = CloneExpressionWithExpressionReplacements(expression.get(), replacements);
            if (!IsExpressionStaticallyTrue(rewritten.get())) {
                push_filters.push_back(std::move(rewritten));
            }
            continue;
        }
        size_t filter_budget = 64;
        if (can_extract_pulled_up_gate &&
            CanRewritePulledUpSingleOrConstFilter(expression.get(), replacements, filter_budget)) {
            auto rewritten = CloneExpressionWithExpressionReplacements(expression.get(), replacements);
            FoldConstantNullExpr(rewritten, /*in_filter_truth_context=*/true);
            std::set<size_t> refs;
            CollectReferencedTables(rewritten.get(), refs);
            if (IsSubset(refs, chain_single_tables)) {
                if (!IsExpressionStaticallyTrue(rewritten.get())) {
                    if (has_single_chain) {
                        push_filters.push_back(std::move(rewritten));
                    } else {
                        zero_table_gate_filters.push_back(std::move(rewritten));
                    }
                }
                continue;
            }
        }
        keep_filters.push_back(std::move(expression));
    }

    if (!push_filters.empty()) {
        std::set<size_t> saved_anc = ancestor_referenced_tables_;
        for (const auto& pe : projection->expressions) {
            if (pe) CollectReferencedTables(pe.get(), ancestor_referenced_tables_);
        }
        for (const auto& kf : keep_filters) {
            if (kf) CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
        }
        projection->children[0] = Rewrite(MakeFilterNode(std::move(projection->children[0]), std::move(push_filters)));
        ancestor_referenced_tables_ = std::move(saved_anc);
        projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
    }

    if (!zero_table_gate_filters.empty()) {
        bool zero_gate_safe = true;
        for (const auto& zf : zero_table_gate_filters) {
            if (ExprMayThrow(zf.get())) {
                zero_gate_safe = false;
                break;
            }
        }
        const bool plan_pullup_empty =
            SubtreeIsPlanTimePullUpEmpty(projection->children[0].get()) &&
            IsSubplanGuaranteedNonThrowing(projection->children[0].get());
        if (plan_pullup_empty ||
            (zero_gate_safe &&
             SubtreeIsPullUpEmpty(projection->children[0].get()) &&
             IsSubplanGuaranteedNonThrowing(projection->children[0].get()))) {
            ForceSubtreeScansEmpty(
                projection->children[0].get(),
                /*preserve_limit_barrier=*/false,
                /*clear_onetime_gates=*/plan_pullup_empty,
                /*from_runtime_contradiction=*/!plan_pullup_empty);
            projection_plan->estimated_cardinality = 0;
        } else {
            std::unique_ptr<LogicalOperator> gate_plan =
                std::make_unique<LogicalDummyScan>(AllocTableIndex());
            gate_plan->estimated_cardinality = 1;
            gate_plan = Rewrite(MakeFilterNode(std::move(gate_plan), std::move(zero_table_gate_filters)));
            auto cp = std::make_unique<LogicalCrossProduct>();
            cp->estimated_cardinality =
                (gate_plan->estimated_cardinality == 0) ? 0 : projection->children[0]->estimated_cardinality;
            cp->children.push_back(std::move(projection->children[0]));
            cp->children.push_back(std::move(gate_plan));
            projection_plan->estimated_cardinality = cp->estimated_cardinality;
            projection->children[0] = std::move(cp);
        }
    }

    if (keep_filters.empty()) {
        return projection_plan;
    }
    return MakeFilterNode(std::move(projection_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> FilterPushdown::PushIntoAggregate(std::unique_ptr<LogicalOperator> filter_plan) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctions(filter->expressions);

    auto aggregate_plan = std::move(filter_plan->children[0]);
    auto* aggregate = static_cast<LogicalAggregate*>(aggregate_plan.get());
    if (aggregate->children.size() != 1 || !aggregate->children[0] || aggregate->groups.empty()) {
        return MakeFilterNode(std::move(aggregate_plan), std::move(filter->expressions));
    }

    std::map<std::pair<size_t, size_t>, Expression*> replacements;
    for (size_t i = 0; i < aggregate->groups.size(); ++i) {
        replacements.emplace(std::make_pair(aggregate->group_index.index, i), aggregate->groups[i].get());
    }

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> push_filters;
    for (auto& expression : filter->expressions) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);
        if (referenced_tables.empty() ||
            referenced_tables.find(aggregate->aggregate_index.index) != referenced_tables.end() ||
            !IsSubset(referenced_tables, std::set<size_t>{aggregate->group_index.index})) {
            keep_filters.push_back(std::move(expression));
            continue;
        }
        push_filters.push_back(CloneExpressionWithExpressionReplacements(expression.get(), replacements));
    }

    if (!push_filters.empty()) {
        aggregate->children[0] = Rewrite(MakeFilterNode(std::move(aggregate->children[0]), std::move(push_filters)));
    }

    if (keep_filters.empty()) {
        return aggregate_plan;
    }
    return MakeFilterNode(std::move(aggregate_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> FilterPushdown::PushIntoSetOperation(std::unique_ptr<LogicalOperator> filter_plan) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctions(filter->expressions);

    auto setop_plan = std::move(filter_plan->children[0]);
    auto* setop = static_cast<LogicalSetOperation*>(setop_plan.get());
    if (setop->setop_type != SetOperationType::UNION || !setop->all ||
        setop->children.size() != 2 || !setop->children[0] || !setop->children[1] ||
        setop->output_names.empty()) {
        return MakeFilterNode(std::move(setop_plan), std::move(filter->expressions));
    }

    const size_t ncols = setop->output_names.size();
    std::vector<ColumnBinding> branch_bindings[2];
    std::vector<std::string> branch_names[2];
    std::vector<core::LogicalType> branch_types[2];
    for (size_t b = 0; b < 2; ++b) {
        if (!TryExtractBranchOutputs(
                setop->children[b].get(), ncols, branch_bindings[b], branch_names[b], &branch_types[b])) {
            return MakeFilterNode(std::move(setop_plan), std::move(filter->expressions));
        }
    }

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> push_filters;
    const std::set<size_t> setop_table{setop->table_index.index};
    for (auto& expression : filter->expressions) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);
        if (!referenced_tables.empty() && IsSubset(referenced_tables, setop_table)) {
            push_filters.push_back(std::move(expression));
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }

    if (push_filters.empty()) {
        return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));
    }

    std::vector<std::unique_ptr<Expression>> branch_filters[2];
    bool branch_false[2] = {false, false};
    for (size_t b = 0; b < 2; ++b) {
        std::vector<std::unique_ptr<BoundColumnRefExpression>> refs;
        std::map<std::pair<size_t, size_t>, Expression*> replacements;
        refs.reserve(ncols);
        for (size_t i = 0; i < ncols; ++i) {
            refs.push_back(std::make_unique<BoundColumnRefExpression>(
                branch_bindings[b][i],
                "setop_branch",
                branch_names[b][i],
                i < branch_types[b].size() ? branch_types[b][i] : core::LogicalType::Invalid()));
            replacements.emplace(std::make_pair(setop->table_index.index, i), refs.back().get());
        }
        branch_filters[b].reserve(push_filters.size());
        for (const auto& expression : push_filters) {
            branch_filters[b].push_back(
                CloneExpressionWithExpressionReplacements(expression.get(), replacements));
        }
        branch_false[b] = IsBranchStaticallyFalse(setop->children[b].get(), branch_filters[b]);
    }

    if (branch_false[0] != branch_false[1]) {
        const size_t survivor = branch_false[0] ? 1 : 0;
        auto survivor_child = std::move(setop->children[survivor]);
        if (!branch_filters[survivor].empty()) {
            survivor_child = Rewrite(MakeFilterNode(
                std::move(survivor_child), std::move(branch_filters[survivor])));
        }
        auto proj = std::make_unique<LogicalProjection>(setop->table_index);
        proj->output_names = setop->output_names;
        proj->output_semantic_keys = setop->output_semantic_keys;
        proj->expressions.reserve(ncols);
        for (size_t i = 0; i < ncols; ++i) {
            std::string col_name = i < setop->output_names.size()
                                       ? setop->output_names[i]
                                       : "col" + std::to_string(i + 1);
            proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                branch_bindings[survivor][i],
                "setop",
                std::move(col_name),
                i < branch_types[survivor].size() ? branch_types[survivor][i] : core::LogicalType::Invalid()));
        }
        proj->estimated_cardinality = survivor_child ? survivor_child->estimated_cardinality : 0;
        proj->children.push_back(std::move(survivor_child));
        if (keep_filters.empty()) {
            return proj;
        }
        return MakeFilterNode(std::move(proj), std::move(keep_filters));
    }

    for (size_t b = 0; b < 2; ++b) {
        if (!branch_filters[b].empty()) {
            setop->children[b] = Rewrite(MakeFilterNode(
                std::move(setop->children[b]), std::move(branch_filters[b])));
        }
    }
    setop->estimated_cardinality =
        (setop->children[0] ? setop->children[0]->estimated_cardinality : 0) +
        (setop->children[1] ? setop->children[1]->estimated_cardinality : 0);

    if (keep_filters.empty()) {
        return setop_plan;
    }
    return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));
}

namespace {
const LogicalOperator* UnwrapPositionalOutputProducer(const LogicalOperator* op) noexcept {
    while (op != nullptr) {
        switch (op->type) {
            case LogicalOperatorType::LOGICAL_FILTER:
            case LogicalOperatorType::LOGICAL_ORDER:
            case LogicalOperatorType::LOGICAL_DISTINCT:
            case LogicalOperatorType::LOGICAL_LIMIT:
            case LogicalOperatorType::LOGICAL_WINDOW:
            case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
                if (op->children.size() == 1 && op->children[0] != nullptr) {
                    op = op->children[0].get();
                    continue;
                }
                return op;
            case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
                if (op->children.size() == 2 && op->children[1] != nullptr) {
                    op = op->children[1].get();
                    continue;
                }
                return op;
            case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
                if (op->children.size() == 3 && op->children[2] != nullptr) {
                    op = op->children[2].get();
                    continue;
                }
                return op;
            default:
                return op;
        }
    }
    return nullptr;
}
} // namespace

std::unique_ptr<LogicalOperator> FilterPushdown::Rewrite(std::unique_ptr<LogicalOperator> plan) {
    std::set<size_t> saved_ancestor_tables = ancestor_referenced_tables_;
    if (plan->type != LogicalOperatorType::LOGICAL_FILTER) {
        auto add_expr_refs = [&](const Expression* e) {
            if (e) {
                CollectReferencedTables(const_cast<Expression*>(e), ancestor_referenced_tables_);
            }
        };
        switch (plan->type) {
            case LogicalOperatorType::LOGICAL_PROJECTION:
                for (const auto& e : static_cast<const LogicalProjection*>(plan.get())->expressions)
                    add_expr_refs(e.get());
                break;
            case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
                const auto* agg = static_cast<const LogicalAggregate*>(plan.get());
                for (const auto& e : agg->groups) add_expr_refs(e.get());
                for (const auto& e : agg->expressions) add_expr_refs(e.get());
                break;
            }
            case LogicalOperatorType::LOGICAL_ORDER:
                for (const auto& o : static_cast<const LogicalOrder*>(plan.get())->orders)
                    add_expr_refs(o.expression.get());
                break;
            case LogicalOperatorType::LOGICAL_DISTINCT:
                for (const auto& e : static_cast<const LogicalDistinct*>(plan.get())->expressions)
                    add_expr_refs(e.get());
                break;
            case LogicalOperatorType::LOGICAL_LIMIT: {
                const auto* lim = static_cast<const LogicalLimit*>(plan.get());
                add_expr_refs(lim->limit_count.get());
                add_expr_refs(lim->limit_offset.get());
                break;
            }
            case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
                add_expr_refs(static_cast<const LogicalExpandRows*>(plan.get())->repeat_count.get());
                break;
            case LogicalOperatorType::LOGICAL_WINDOW: {
                const auto* win = static_cast<const LogicalWindow*>(plan.get());
                for (const auto& e : win->partitions) add_expr_refs(e.get());
                for (const auto& o : win->orders) add_expr_refs(o.expression.get());
                for (const auto& we : win->window_exprs) {
                    for (const auto& a : we.args) add_expr_refs(a.get());
                    add_expr_refs(we.filter_expr.get());
                }
                break;
            }
            case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
            case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
            case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
                for (const auto& e : static_cast<const LogicalComparisonJoin*>(plan.get())->conditions)
                    add_expr_refs(e.get());
                if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                    plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
                    for (const auto& cc : static_cast<const LogicalDependentJoin*>(plan.get())->correlated_columns)
                        ancestor_referenced_tables_.insert(cc.table_index.index);
                }
                break;
            }
            case LogicalOperatorType::LOGICAL_SET_OPERATION:
                for (const auto& ch : plan->children) {
                    const LogicalOperator* prod = UnwrapPositionalOutputProducer(ch.get());
                    if (prod && prod->type != LogicalOperatorType::LOGICAL_PROJECTION &&
                        prod->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
                        CollectOutputTables(ch.get(), ancestor_referenced_tables_);
                    }
                }
                break;
            case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
                for (const auto& ob : static_cast<const LogicalMaterializedCTE*>(plan.get())->output_bindings)
                    ancestor_referenced_tables_.insert(ob.table_index.index);
                break;
            case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
                const auto* rcte = static_cast<const LogicalRecursiveCTE*>(plan.get());
                for (const auto& ob : rcte->output_bindings)
                    ancestor_referenced_tables_.insert(ob.table_index.index);
                for (const auto& rob : rcte->recursive_output_bindings)
                    ancestor_referenced_tables_.insert(rob.table_index.index);
                break;
            }
            default:
                break;
        }
    }
    struct AncestorTablesGuard {
        std::set<size_t>& dst;
        std::set<size_t> saved;
        ~AncestorTablesGuard() { dst = std::move(saved); }
    } ancestor_guard{ancestor_referenced_tables_, std::move(saved_ancestor_tables)};

    for (auto& child : plan->children) {
        child = Rewrite(std::move(child));
    }

    if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        plan = PushJoinConditionFilters(*this, std::move(plan));
    }

    if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
        plan->children.size() != 1 ||
        !plan->children[0]) {
        return plan;
    }

    auto* filter = static_cast<LogicalFilter*>(plan.get());
    SplitConjunctions(filter->expressions);

    if (plan->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        plan->children[0]->children.size() == 1 &&
        plan->children[0]->children[0] &&
        !ExprListHasConstFalseOrNull(filter->expressions)) {
        return PushIntoProjection(std::move(plan));
    }

    if (HasContradictoryConjuncts(filter->expressions)) {
        const bool has_plan_false = ExprListHasPlanTimeConstFalseOrNull(filter->expressions);
        const bool has_const_false = has_plan_false || ExprListHasConstFalseOrNull(filter->expressions);
        if (has_const_false) {
            ForceSubtreeScansEmpty(
                plan->children[0].get(),
                /*preserve_limit_barrier=*/false,
                /*clear_onetime_gates=*/has_plan_false,
                /*from_runtime_contradiction=*/false);
        } else {
            ForceSubtreeScansEmptyIfSafe(
                plan->children[0].get(),
                /*from_runtime_contradiction=*/true);
        }
        if (has_const_false ||
            (!ExprListHasNoExecAcl(filter->expressions) &&
             IsSubplanGuaranteedNonThrowing(plan->children[0].get()))) {
            filter->expressions.clear();
            filter->expressions.push_back(
                MakeFalseConstant(/*from_runtime_contradiction=*/!has_const_false));
        }
        plan->estimated_cardinality = 0;
        return plan;
    }

    auto& child = plan->children[0];
    if (child->type == LogicalOperatorType::LOGICAL_FILTER &&
        child->children.size() == 1 &&
        child->children[0]) {
        auto* child_filter = static_cast<LogicalFilter*>(child.get());
        for (auto& expression : filter->expressions) {
            child_filter->expressions.push_back(std::move(expression));
        }
        return Rewrite(std::move(child));
    }
    if (child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
        return PushIntoCrossProduct(std::move(plan));
    }

    if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        child->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        child->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        auto join_plan = std::move(child);
        auto* join = static_cast<LogicalComparisonJoin*>(join_plan.get());

        std::set<size_t> left_tables;
        std::set<size_t> right_tables;
        CollectOutputTables(join->children[0].get(), left_tables);
        CollectOutputTables(join->children[1].get(), right_tables);

        /*
         * Outer-join null-rejection reduction (matching PostgreSQL's
         * reduce_outer_joins): if any top-level WHERE predicate cannot evaluate
         * to TRUE when all columns of the nullable side are NULL, NULL-extended
         * rows are guaranteed to be rejected and the outer join reduces to an
         * inner (or one-sided outer) join.
         */
        if (join_plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
            !join->dependent &&
            (join->join_type == JOIN_LEFT ||
             join->join_type == JOIN_RIGHT ||
             join->join_type == JOIN_FULL)) {
            enum class NullEvalState : uint8_t {
                ALWAYS_NULL,
                ALWAYS_FALSE,
                NEVER_TRUE,
                ALWAYS_TRUE,
                ALWAYS_NON_NULL,
                UNKNOWN,
            };
            auto is_never_true = [](NullEvalState s) noexcept {
                return s == NullEvalState::ALWAYS_NULL ||
                       s == NullEvalState::ALWAYS_FALSE ||
                       s == NullEvalState::NEVER_TRUE;
            };
            auto is_always_non_null = [](NullEvalState s) noexcept {
                return s == NullEvalState::ALWAYS_TRUE ||
                       s == NullEvalState::ALWAYS_FALSE ||
                       s == NullEvalState::ALWAYS_NON_NULL;
            };
            auto eval_under_nulls = [&](auto&& self,
                                        const Expression* e,
                                        const std::set<size_t>& null_tbls) -> NullEvalState {
                if (!e) {
                    return NullEvalState::UNKNOWN;
                }
                switch (e->type) {
                    case ExpressionType::BOUND_COLUMN_REF: {
                        const auto* cr = static_cast<const BoundColumnRefExpression*>(e);
                        return null_tbls.count(cr->binding.table_index.index) > 0
                            ? NullEvalState::ALWAYS_NULL
                            : NullEvalState::UNKNOWN;
                    }
                    case ExpressionType::BOUND_CONSTANT: {
                        const auto* c = static_cast<const BoundConstantExpression*>(e);
                        if (IsParamConstant(c)) {
                            return NullEvalState::UNKNOWN;
                        }
                        if (c->IsNull()) {
                            return NullEvalState::ALWAYS_NULL;
                        }
                        if (c->return_type.id == core::LogicalTypeId::BOOLEAN) {
                            bool bval = false;
                            if (c->val.HasInt64()) {
                                bval = (c->val.GetInt64() != 0);
                                return bval ? NullEvalState::ALWAYS_TRUE : NullEvalState::ALWAYS_FALSE;
                            }
                            const std::string& t = c->Text();
                            if (t == "true" || t == "TRUE" || t == "t" || t == "1") {
                                return NullEvalState::ALWAYS_TRUE;
                            }
                            if (t == "false" || t == "FALSE" || t == "f" || t == "0") {
                                return NullEvalState::ALWAYS_FALSE;
                            }
                        }
                        return NullEvalState::ALWAYS_NON_NULL;
                    }
                    case ExpressionType::BOUND_CAST: {
                        const auto* cast = static_cast<const BoundCastExpression*>(e);
                        const NullEvalState cs = self(self, cast->child.get(), null_tbls);
                        if (cs == NullEvalState::ALWAYS_NULL && !cast->try_cast && cast->return_type.IsValid()) {
                            return NullEvalState::ALWAYS_NULL;
                        }
                        return NullEvalState::UNKNOWN;
                    }
                    case ExpressionType::BOUND_CONJUNCTION: {
                        const auto* conj = static_cast<const BoundConjunctionExpression*>(e);
                        if (conj->conjunction_kind == ConjunctionKind::NOT) {
                            if (conj->children.size() != 1) {
                                return NullEvalState::UNKNOWN;
                            }
                            const NullEvalState cs = self(self, conj->children[0].get(), null_tbls);
                            if (cs == NullEvalState::ALWAYS_NULL) return NullEvalState::ALWAYS_NULL;
                            if (cs == NullEvalState::ALWAYS_FALSE) return NullEvalState::ALWAYS_TRUE;
                            if (cs == NullEvalState::ALWAYS_TRUE) return NullEvalState::ALWAYS_FALSE;
                            return NullEvalState::UNKNOWN;
                        }
                        if (conj->conjunction_kind == ConjunctionKind::AND) {
                            bool saw_null = false;
                            bool saw_never_true = false;
                            bool saw_unknown = false;
                            for (const auto& ch : conj->children) {
                                const NullEvalState cs = self(self, ch.get(), null_tbls);
                                if (cs == NullEvalState::ALWAYS_FALSE) return NullEvalState::ALWAYS_FALSE;
                                if (cs == NullEvalState::ALWAYS_NULL) saw_null = true;
                                else if (cs == NullEvalState::NEVER_TRUE) saw_never_true = true;
                                else if (cs == NullEvalState::UNKNOWN) saw_unknown = true;
                            }
                            if (saw_null && !saw_never_true && !saw_unknown) {
                                return NullEvalState::ALWAYS_NULL;
                            }
                            if (saw_null || saw_never_true) {
                                return NullEvalState::NEVER_TRUE;
                            }
                            return saw_unknown ? NullEvalState::UNKNOWN : NullEvalState::ALWAYS_TRUE;
                        }
                        if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty()) {
                            bool all_false = true;
                            bool all_null = true;
                            bool all_never_true = true;
                            for (const auto& ch : conj->children) {
                                const NullEvalState cs = self(self, ch.get(), null_tbls);
                                if (cs == NullEvalState::ALWAYS_TRUE) return NullEvalState::ALWAYS_TRUE;
                                if (cs != NullEvalState::ALWAYS_FALSE) all_false = false;
                                if (cs != NullEvalState::ALWAYS_NULL) all_null = false;
                                if (!is_never_true(cs)) all_never_true = false;
                            }
                            if (all_false) return NullEvalState::ALWAYS_FALSE;
                            if (all_null) return NullEvalState::ALWAYS_NULL;
                            if (all_never_true) return NullEvalState::NEVER_TRUE;
                        }
                        return NullEvalState::UNKNOWN;
                    }
                    case ExpressionType::BOUND_CASE: {
                        const auto* cs = static_cast<const BoundCaseExpression*>(e);
                        bool any_branch_possible = false;
                        bool all_possible_null = true;
                        bool all_possible_never_true = true;
                        for (const auto& chk : cs->case_checks) {
                            const NullEvalState ws = self(self, chk.when_expr.get(), null_tbls);
                            if (is_never_true(ws)) {
                                continue;
                            }
                            const NullEvalState ts = self(self, chk.then_expr.get(), null_tbls);
                            if (ws == NullEvalState::ALWAYS_TRUE) {
                                if (!any_branch_possible) {
                                    return ts;
                                }
                                if (ts != NullEvalState::ALWAYS_NULL) all_possible_null = false;
                                if (!is_never_true(ts)) all_possible_never_true = false;
                                if (all_possible_null) return NullEvalState::ALWAYS_NULL;
                                if (all_possible_never_true) return NullEvalState::NEVER_TRUE;
                                return NullEvalState::UNKNOWN;
                            }
                            any_branch_possible = true;
                            if (ts != NullEvalState::ALWAYS_NULL) all_possible_null = false;
                            if (!is_never_true(ts)) all_possible_never_true = false;
                        }
                        const NullEvalState es = cs->else_expr
                            ? self(self, cs->else_expr.get(), null_tbls)
                            : NullEvalState::ALWAYS_NULL;
                        if (!any_branch_possible) {
                            return es;
                        }
                        if (es != NullEvalState::ALWAYS_NULL) all_possible_null = false;
                        if (!is_never_true(es)) all_possible_never_true = false;
                        if (all_possible_null) return NullEvalState::ALWAYS_NULL;
                        if (all_possible_never_true) return NullEvalState::NEVER_TRUE;
                        return NullEvalState::UNKNOWN;
                    }
                    case ExpressionType::BOUND_FUNCTION: {
                        const auto* fn = static_cast<const BoundFunctionExpression*>(e);
                        if (fn->winref != 0 || fn->filter_expr != nullptr) {
                            return NullEvalState::UNKNOWN;
                        }
                        std::string lname = fn->function_name;
                        std::transform(lname.begin(), lname.end(), lname.begin(),
                                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                        if (fn->children.size() == 1) {
                            const NullEvalState a0 = self(self, fn->children[0].get(), null_tbls);
                            if (lname == "is_null" || lname == "is_unknown") {
                                if (a0 == NullEvalState::ALWAYS_NULL) return NullEvalState::ALWAYS_TRUE;
                                if (is_always_non_null(a0))
                                    return NullEvalState::ALWAYS_FALSE;
                                return NullEvalState::UNKNOWN;
                            }
                            if (lname == "is_not_null" || lname == "is_not_unknown") {
                                if (a0 == NullEvalState::ALWAYS_NULL) return NullEvalState::ALWAYS_FALSE;
                                if (is_always_non_null(a0))
                                    return NullEvalState::ALWAYS_TRUE;
                                return NullEvalState::UNKNOWN;
                            }
                            if (lname == "is_true") {
                                if (a0 == NullEvalState::ALWAYS_TRUE) return NullEvalState::ALWAYS_TRUE;
                                if (is_never_true(a0)) return NullEvalState::ALWAYS_FALSE;
                                return NullEvalState::UNKNOWN;
                            }
                            if (lname == "is_not_true") {
                                if (a0 == NullEvalState::ALWAYS_TRUE) return NullEvalState::ALWAYS_FALSE;
                                if (is_never_true(a0)) return NullEvalState::ALWAYS_TRUE;
                                return NullEvalState::UNKNOWN;
                            }
                            if (lname == "is_false") {
                                if (a0 == NullEvalState::ALWAYS_FALSE) return NullEvalState::ALWAYS_TRUE;
                                if (a0 == NullEvalState::ALWAYS_NULL || a0 == NullEvalState::ALWAYS_TRUE)
                                    return NullEvalState::ALWAYS_FALSE;
                                return NullEvalState::UNKNOWN;
                            }
                            if (lname == "is_not_false") {
                                if (a0 == NullEvalState::ALWAYS_FALSE) return NullEvalState::ALWAYS_FALSE;
                                if (a0 == NullEvalState::ALWAYS_NULL || a0 == NullEvalState::ALWAYS_TRUE)
                                    return NullEvalState::ALWAYS_TRUE;
                                return NullEvalState::UNKNOWN;
                            }
                            if (lname == "bool_not" || lname == "not" ||
                                (fn->bound_fn.IsValid() &&
                                 fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
                                 fn->bound_fn.native_kernel_id == core::NativeKernelId::kBoolNot)) {
                                if (a0 == NullEvalState::ALWAYS_NULL) return NullEvalState::ALWAYS_NULL;
                                if (a0 == NullEvalState::ALWAYS_FALSE) return NullEvalState::ALWAYS_TRUE;
                                if (a0 == NullEvalState::ALWAYS_TRUE) return NullEvalState::ALWAYS_FALSE;
                                return NullEvalState::UNKNOWN;
                            }
                        }
                        if (lname == "coalesce" ||
                            (fn->bound_fn.IsValid() &&
                             fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
                             fn->bound_fn.native_kernel_id == core::NativeKernelId::kCoalesce)) {
                            bool all_null = true;
                            bool all_never_true = true;
                            for (const auto& ch : fn->children) {
                                const NullEvalState cs = self(self, ch.get(), null_tbls);
                                if (cs == NullEvalState::ALWAYS_NULL) continue;
                                if (all_null && is_always_non_null(cs)) {
                                    return cs;
                                }
                                all_null = false;
                                if (!is_never_true(cs)) all_never_true = false;
                            }
                            if (all_null) return NullEvalState::ALWAYS_NULL;
                            if (all_never_true) return NullEvalState::NEVER_TRUE;
                            return NullEvalState::UNKNOWN;
                        }
                        const bool is_non_strict_special =
                            lname == "is_distinct_from" ||
                            lname == "is_not_distinct_from" ||
                            lname == "nullif";
                        const bool is_strict =
                            !is_non_strict_special &&
                            (lname == "=" || lname == "<>" || lname == "!=" ||
                             lname == "<" || lname == "<=" || lname == ">" || lname == ">=" ||
                             (fn->bound_fn.IsValid() &&
                              fn->bound_fn.properties.default_null_behavior &&
                              !(fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
                                fn->bound_fn.native_kernel_id == core::NativeKernelId::kInConstSet)));
                        if (is_strict) {
                            for (const auto& ch : fn->children) {
                                if (self(self, ch.get(), null_tbls) == NullEvalState::ALWAYS_NULL) {
                                    return NullEvalState::ALWAYS_NULL;
                                }
                            }
                        }
                        return NullEvalState::UNKNOWN;
                    }
                    default:
                        return NullEvalState::UNKNOWN;
                }
            };
            auto filters_reject_nulls = [&](const std::set<size_t>& null_tbls) -> bool {
                if (null_tbls.empty()) {
                    return false;
                }
                for (const auto& f : filter->expressions) {
                    if (is_never_true(eval_under_nulls(eval_under_nulls, f.get(), null_tbls))) {
                        return true;
                    }
                }
                return false;
            };
            if (join->join_type == JOIN_LEFT) {
                if (filters_reject_nulls(right_tables)) {
                    join->join_type = JOIN_INNER;
                    join_plan = PushJoinConditionFilters(*this, std::move(join_plan));
                    if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
                        plan->children[0] = std::move(join_plan);
                        return PushIntoCrossProduct(std::move(plan));
                    }
                    join = static_cast<LogicalComparisonJoin*>(join_plan.get());
                }
            } else if (join->join_type == JOIN_RIGHT) {
                if (filters_reject_nulls(left_tables)) {
                    join->join_type = JOIN_INNER;
                    join_plan = PushJoinConditionFilters(*this, std::move(join_plan));
                    if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
                        plan->children[0] = std::move(join_plan);
                        return PushIntoCrossProduct(std::move(plan));
                    }
                    join = static_cast<LogicalComparisonJoin*>(join_plan.get());
                }
            } else if (join->join_type == JOIN_FULL) {
                const bool rej_right = filters_reject_nulls(right_tables);
                const bool rej_left = filters_reject_nulls(left_tables);
                if (rej_right && rej_left) {
                    join->join_type = JOIN_INNER;
                } else if (rej_right) {
                    join->join_type = JOIN_LEFT;
                } else if (rej_left) {
                    join->join_type = JOIN_RIGHT;
                }
                if (rej_right || rej_left) {
                    join_plan = PushJoinConditionFilters(*this, std::move(join_plan));
                    if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
                        plan->children[0] = std::move(join_plan);
                        return PushIntoCrossProduct(std::move(plan));
                    }
                    join = static_cast<LogicalComparisonJoin*>(join_plan.get());
                }
            }
        }

        auto push_policy = GetJoinConditionPushPolicy(*join_plan);

        std::vector<std::unique_ptr<Expression>> keep_filters;
        std::vector<std::unique_ptr<Expression>> left_filters;
        std::vector<std::unique_ptr<Expression>> right_filters;
        const bool route_non_left_to_right =
            push_policy.push_right &&
            (join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI);
        SplitFiltersByChildTables(filter->expressions, left_tables, right_tables, route_non_left_to_right,
                                  keep_filters, left_filters, right_filters);

        const bool is_setop_join =
            join->null_keys_match &&
            (join->join_type == JOIN_ANTI || join->join_type == JOIN_SEMI);
        auto reject_throwing_setop_filters = [&](std::vector<std::unique_ptr<Expression>>& side_filters) {
            if (!is_setop_join) {
                return;
            }
            std::vector<std::unique_ptr<Expression>> safe;
            safe.reserve(side_filters.size());
            for (auto& expr : side_filters) {
                /* EXCEPT / INTERSECT lower to null-matching ANTI / SEMI joins.
                 * Predicates that can throw (e.g. 1 / x < 0 on -0.0 eliminated by
                 * 0.0) or inspect textual formatting of values treated as equal by
                 * EXCEPT/INTERSECT (e.g. INTERVAL '30 days' vs '1 month') must stay
                 * above the setop join. */
                if (!IsSafeSetopPushFilter(expr.get())) {
                    keep_filters.push_back(std::move(expr));
                } else {
                    safe.push_back(std::move(expr));
                }
            }
            side_filters = std::move(safe);
        };
        reject_throwing_setop_filters(left_filters);
        reject_throwing_setop_filters(right_filters);
        if (join->join_type == JOIN_SINGLE && !left_filters.empty()) {
            const bool keep_or_anc = !keep_filters.empty();
            std::vector<std::unique_ptr<Expression>> safe_left;
            safe_left.reserve(left_filters.size());
            for (auto& lf : left_filters) {
                if (keep_or_anc && !IsGuaranteedNonThrowingPushExpr(lf.get())) {
                    keep_filters.push_back(std::move(lf));
                } else {
                    safe_left.push_back(std::move(lf));
                }
            }
            left_filters = std::move(safe_left);
        }

        const bool can_push_where_left =
            join->join_type != JOIN_RIGHT && join->join_type != JOIN_FULL;
        const bool can_push_where_right =
            join->join_type == JOIN_INNER ||
            join->join_type == JOIN_RIGHT ||
            join->join_type == JOIN_SEMI ||
            join->join_type == JOIN_ANTI;

        if (!left_filters.empty()) {
            if (can_push_where_left) {
                /* For LEFT JOIN, any equality L.a = const pushed to the left
                 * side implies R.b = const on the right side whenever L.a = R.b
                 * is a top-level ON condition: non-matching right rows can never
                 * match a surviving left row. */
                if (join->join_type == JOIN_LEFT ||
                    join->join_type == JOIN_ANTI ||
                    join->join_type == JOIN_SEMI) {
                    std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> left_const_eqs;
                    for (const auto& lf : left_filters) {
                        if (!lf || lf->type != ExpressionType::BOUND_FUNCTION) continue;
                        const auto* fn = static_cast<const BoundFunctionExpression*>(lf.get());
                        if (fn->function_name != "=" || fn->children.size() != 2) continue;
                        const BoundColumnRefExpression* col = nullptr;
                        const BoundConstantExpression* con = nullptr;
                        if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF) {
                            col = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
                            con = UnwrapConstantExpr(fn->children[1].get());
                        } else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF) {
                            col = static_cast<const BoundColumnRefExpression*>(fn->children[1].get());
                            con = UnwrapConstantExpr(fn->children[0].get());
                        }
                        if (col && con && !con->IsNull() && !IsParamConstant(con)) {
                            left_const_eqs[{col->binding.table_index.index, col->binding.column_index.index}] = con;
                        }
                    }
                    if (!left_const_eqs.empty()) {
                        SplitConjunctions(join->conditions);
                        std::vector<std::unique_ptr<Expression>> derived_right_filters;
                        for (const auto& cond : join->conditions) {
                            if (!cond || cond->type != ExpressionType::BOUND_FUNCTION) continue;
                            const auto* fn = static_cast<const BoundFunctionExpression*>(cond.get());
                            if (auto derived = TryDeriveRightFilterFromLeftConstant(
                                    fn, left_const_eqs, right_tables)) {
                                derived_right_filters.push_back(std::move(derived));
                            }
                        }
                        if (!derived_right_filters.empty()) {
                            join->children[1] = Rewrite(MakeFilterNode(
                                std::move(join->children[1]), std::move(derived_right_filters)));
                        }
                    }
                }
                join->children[0] = Rewrite(MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
            } else {
                for (auto& expression : left_filters) {
                    keep_filters.push_back(std::move(expression));
                }
            }
        }
        if (!right_filters.empty()) {
            if (can_push_where_right && push_policy.push_right) {
                join->children[1] = Rewrite(MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
            } else {
                for (auto& expression : right_filters) {
                    keep_filters.push_back(std::move(expression));
                }
            }
        }

		if (keep_filters.empty()) {
			return join_plan;
		}
		SimplifyExistsStyleMarkJoinFilter(join_plan, keep_filters);
		if (keep_filters.empty()) {
			return join_plan;
		}
		if (join_plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			join->join_type == JOIN_SINGLE &&
			!join->dependent &&
			!join->has_mark_index &&
			join->conditions.empty() &&
			join->children.size() == 2 && join->children[0] && join->children[1]) {
			auto has_any_delim_get = [](auto&& self, const LogicalOperator* op) -> bool {
				if (!op) return false;
				if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET) return true;
				for (const auto& ch : op->children) {
					if (self(self, ch.get())) return true;
				}
				return false;
			};
			auto is_uncorr_single_link = [&](const LogicalOperator* op) -> bool {
				if (!op || op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
					op->children.size() != 2 || !op->children[0] || !op->children[1]) {
					return false;
				}
				const auto* sj = static_cast<const LogicalComparisonJoin*>(op);
				return sj->join_type == JOIN_SINGLE &&
					   !sj->dependent &&
					   !sj->has_mark_index &&
					   sj->conditions.empty() &&
					   !has_any_delim_get(has_any_delim_get, sj->children[1].get());
			};
			std::vector<LogicalOperator*> single_chain;
			std::set<size_t> chain_single_tables;
			bool chain_all_safe = true;
			LogicalOperator* cursor = join_plan.get();
			while (is_uncorr_single_link(cursor)) {
				single_chain.push_back(cursor);
				CollectOutputTables(cursor->children[1].get(), chain_single_tables);
				if (!IsSubplanProvablyAtMostOneRow(cursor->children[1].get()) ||
					!IsSubplanGuaranteedNonThrowing(cursor->children[1].get())) {
					chain_all_safe = false;
				}
				cursor = cursor->children[0].get();
			}
			LogicalOperator* bottom_single = single_chain.empty() ? nullptr : single_chain.back();
			LogicalOperator* inner_op = bottom_single ? bottom_single->children[0].get() : nullptr;

			/* Extract predicates referencing ONLY uncorrelated scalar subqueries
			 * (or 0-table pseudoconstants) into an explicit 1-row LogicalDummyScan
			 * gate so they evaluate once before scanning the base relation,
			 * matching PostgreSQL's One-Time Filter over InitPlans.  When
			 * `inner_op` sits behind a subquery pull-up barrier (such as LIMIT),
			 * true bind-time One-Time Filters were already placed into
			 * `__yaap_onetime_gate`; predicates whose column refs were only
			 * folded away later remained per-row SubqueryScan Filters in
			 * PostgreSQL, so never hoist throwing predicates ahead of `inner_op`. */
			const bool inner_blocks_pullup = SubtreeBlocksSubqueryPullup(inner_op);
			if (inner_op && !IsDummyRootedGateSubtree(inner_op)) {
				std::vector<std::unique_ptr<Expression>> single_only_filters;
				std::vector<std::unique_ptr<Expression>> non_single_filters;
				std::set<size_t> needed_single_tables;
				auto expr_has_runtime_derived_const = [](auto&& self, const Expression* e) noexcept -> bool {
					if (!e) return false;
					switch (e->type) {
						case ExpressionType::BOUND_CONSTANT:
							return static_cast<const BoundConstantExpression*>(e)->runtime_derived;
						case ExpressionType::BOUND_CAST:
							return self(self, static_cast<const BoundCastExpression*>(e)->child.get());
						case ExpressionType::BOUND_FUNCTION: {
							const auto* fn = static_cast<const BoundFunctionExpression*>(e);
							for (const auto& c : fn->children)
								if (self(self, c.get())) return true;
							return self(self, fn->filter_expr.get());
						}
						case ExpressionType::BOUND_CONJUNCTION:
							for (const auto& c : static_cast<const BoundConjunctionExpression*>(e)->children)
								if (self(self, c.get())) return true;
							return false;
						case ExpressionType::BOUND_CASE: {
							const auto* cs = static_cast<const BoundCaseExpression*>(e);
							for (const auto& chk : cs->case_checks)
								if (self(self, chk.when_expr.get()) || self(self, chk.then_expr.get()))
									return true;
							return self(self, cs->else_expr.get());
						}
						case ExpressionType::BOUND_AGGREGATE: {
							const auto* agg = static_cast<const BoundAggregateExpression*>(e);
							for (const auto& c : agg->children)
								if (self(self, c.get())) return true;
							return self(self, agg->filter_expr.get());
						}
						default:
							return false;
					}
				};
				for (auto& f : keep_filters) {
					std::set<size_t> refs;
					CollectReferencedTables(f.get(), refs);
					const bool f_may_throw = ExprMayThrow(f.get());
					const bool allow_hoist =
						!(f_may_throw && expr_has_runtime_derived_const(expr_has_runtime_derived_const, f.get())) &&
						(!inner_blocks_pullup || (chain_all_safe && !f_may_throw));
					if (allow_hoist && IsSubset(refs, chain_single_tables)) {
						needed_single_tables.insert(refs.begin(), refs.end());
						single_only_filters.push_back(std::move(f));
					} else {
						non_single_filters.push_back(std::move(f));
					}
				}
				if (!single_only_filters.empty()) {
					auto sub_refs_table = [](auto&& self, const LogicalOperator* node, size_t target_t) -> bool {
						if (!node) return false;
						auto expr_refs = [&](const Expression* e) {
							std::set<size_t> er;
							CollectReferencedTables(const_cast<Expression*>(e), er);
							return er.count(target_t) > 0;
						};
						switch (node->type) {
							case LogicalOperatorType::LOGICAL_GET:
								for (const auto& e : static_cast<const LogicalGet*>(node)->filters)
									if (expr_refs(e.get())) return true;
								break;
							case LogicalOperatorType::LOGICAL_FILTER:
								for (const auto& e : static_cast<const LogicalFilter*>(node)->expressions)
									if (expr_refs(e.get())) return true;
								break;
							case LogicalOperatorType::LOGICAL_PROJECTION:
								for (const auto& e : static_cast<const LogicalProjection*>(node)->expressions)
									if (expr_refs(e.get())) return true;
								break;
							case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
								const auto* agg = static_cast<const LogicalAggregate*>(node);
								for (const auto& e : agg->groups) if (expr_refs(e.get())) return true;
								for (const auto& e : agg->expressions) if (expr_refs(e.get())) return true;
								break;
							}
							case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
							case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
							case LogicalOperatorType::LOGICAL_DELIM_JOIN:
								for (const auto& e : static_cast<const LogicalComparisonJoin*>(node)->conditions)
									if (expr_refs(e.get())) return true;
								break;
							default:
								break;
						}
						for (const auto& ch : node->children) {
							if (self(self, ch.get(), target_t)) return true;
						}
						return false;
					};
					bool expanded = true;
					while (expanded) {
						expanded = false;
						for (LogicalOperator* s_op : single_chain) {
							std::set<size_t> s_out;
							CollectOutputTables(s_op->children[1].get(), s_out);
							bool selected = false;
							for (size_t t : s_out) {
								if (needed_single_tables.count(t)) {
									selected = true;
									break;
								}
							}
							if (!selected) continue;
							for (size_t t : chain_single_tables) {
								if (!needed_single_tables.count(t) &&
									sub_refs_table(sub_refs_table, s_op->children[1].get(), t)) {
									needed_single_tables.insert(t);
									expanded = true;
								}
							}
						}
					}

					std::vector<std::unique_ptr<LogicalOperator>> extracted_singles;
					std::unique_ptr<LogicalOperator>* slot = &join_plan;
					while (*slot && is_uncorr_single_link(slot->get())) {
						std::set<size_t> s_out;
						CollectOutputTables((*slot)->children[1].get(), s_out);
						bool extract_this = false;
						for (size_t t : s_out) {
							if (needed_single_tables.count(t)) {
								extract_this = true;
								break;
							}
						}
						if (extract_this) {
							auto shell = std::move(*slot);
							*slot = std::move(shell->children[0]);
							extracted_singles.push_back(std::move(shell));
						} else {
							slot = &(*slot)->children[0];
						}
					}

					std::unique_ptr<LogicalOperator> gate_plan =
						std::make_unique<LogicalDummyScan>(AllocTableIndex());
					gate_plan->estimated_cardinality = 1;
					for (auto it = extracted_singles.rbegin(); it != extracted_singles.rend(); ++it) {
						(*it)->children[0] = std::move(gate_plan);
						(*it)->estimated_cardinality = 1;
						gate_plan = std::move(*it);
					}
					gate_plan = Rewrite(MakeFilterNode(std::move(gate_plan), std::move(single_only_filters)));

					std::unique_ptr<LogicalOperator> base_plan = non_single_filters.empty()
						? std::move(join_plan)
						: Rewrite(MakeFilterNode(std::move(join_plan), std::move(non_single_filters)));

					const bool plan_pullup_empty = SubtreeIsPlanTimePullUpEmpty(base_plan.get());
					if (SubtreeIsPullUpEmpty(base_plan.get()) &&
						IsSubplanGuaranteedNonThrowing(base_plan.get())) {
						ForceSubtreeScansEmpty(
							base_plan.get(),
							/*preserve_limit_barrier=*/false,
							/*clear_onetime_gates=*/plan_pullup_empty,
							/*from_runtime_contradiction=*/!plan_pullup_empty);
						if (plan_pullup_empty || IsSubplanGuaranteedNonThrowing(gate_plan.get())) {
							ForceSubtreeScansEmpty(
								gate_plan.get(),
								/*preserve_limit_barrier=*/false,
								/*clear_onetime_gates=*/plan_pullup_empty,
								/*from_runtime_contradiction=*/!plan_pullup_empty);
							gate_plan->estimated_cardinality = 0;
						}
					}

					auto cp = std::make_unique<LogicalCrossProduct>();
					cp->estimated_cardinality =
						(gate_plan->estimated_cardinality == 0) ? 0 : base_plan->estimated_cardinality;
					cp->children.push_back(std::move(base_plan));
					cp->children.push_back(std::move(gate_plan));
					return cp;
				}
				keep_filters = std::move(non_single_filters);
			}

			if (!keep_filters.empty() &&
				inner_op &&
				inner_op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
				inner_op->children.size() == 1 &&
				inner_op->children[0] &&
				!inner_blocks_pullup &&
				!IsDummyRootedGateSubtree(inner_op)) {
				auto* proj = static_cast<LogicalProjection*>(inner_op);
				bool single_used_above = false;
				for (size_t st : chain_single_tables) {
					if (ancestor_referenced_tables_.count(st) != 0) {
						single_used_above = true;
						break;
					}
				}
				auto sub_refs_proj = [&](auto&& self, const LogicalOperator* node) -> bool {
					if (!node) return false;
					auto expr_refs_proj = [&](const Expression* e) {
						if (!e) return false;
						std::set<size_t> er;
						CollectReferencedTables(const_cast<Expression*>(e), er);
						return er.count(proj->table_index.index) != 0;
					};
					switch (node->type) {
						case LogicalOperatorType::LOGICAL_GET:
							for (const auto& e : static_cast<const LogicalGet*>(node)->filters)
								if (expr_refs_proj(e.get())) return true;
							break;
						case LogicalOperatorType::LOGICAL_FILTER:
							for (const auto& e : static_cast<const LogicalFilter*>(node)->expressions)
								if (expr_refs_proj(e.get())) return true;
							break;
						case LogicalOperatorType::LOGICAL_PROJECTION:
							for (const auto& e : static_cast<const LogicalProjection*>(node)->expressions)
								if (expr_refs_proj(e.get())) return true;
							break;
						case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
							const auto* agg = static_cast<const LogicalAggregate*>(node);
							for (const auto& e : agg->groups) if (expr_refs_proj(e.get())) return true;
							for (const auto& e : agg->expressions) if (expr_refs_proj(e.get())) return true;
							break;
						}
						case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
						case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
						case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
							const auto* cj = static_cast<const LogicalComparisonJoin*>(node);
							for (const auto& e : cj->conditions) if (expr_refs_proj(e.get())) return true;
							if (node->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
							    node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
								const auto* dj = static_cast<const LogicalDependentJoin*>(node);
								for (const auto& cc : dj->correlated_columns)
									if (cc.table_index.index == proj->table_index.index) return true;
							}
							break;
						}
						case LogicalOperatorType::LOGICAL_ORDER:
							for (const auto& o : static_cast<const LogicalOrder*>(node)->orders)
								if (expr_refs_proj(o.expression.get())) return true;
							break;
						case LogicalOperatorType::LOGICAL_DISTINCT:
							for (const auto& e : static_cast<const LogicalDistinct*>(node)->expressions)
								if (expr_refs_proj(e.get())) return true;
							break;
						case LogicalOperatorType::LOGICAL_WINDOW: {
							const auto* win = static_cast<const LogicalWindow*>(node);
							for (const auto& e : win->partitions) if (expr_refs_proj(e.get())) return true;
							for (const auto& o : win->orders) if (expr_refs_proj(o.expression.get())) return true;
							for (const auto& we : win->window_exprs) {
								for (const auto& a : we.args) if (expr_refs_proj(a.get())) return true;
								if (expr_refs_proj(we.filter_expr.get())) return true;
							}
							break;
						}
						case LogicalOperatorType::LOGICAL_LIMIT: {
							const auto* lim = static_cast<const LogicalLimit*>(node);
							if (expr_refs_proj(lim->limit_count.get()) ||
							    expr_refs_proj(lim->limit_offset.get())) return true;
							break;
						}
						default:
							break;
					}
					for (const auto& ch : node->children)
						if (self(self, ch.get())) return true;
					return false;
				};
				bool chain_refs_proj = false;
				for (const LogicalOperator* s_op : single_chain) {
					const auto* sj = static_cast<const LogicalComparisonJoin*>(s_op);
					for (const auto& cond : sj->conditions) {
						std::set<size_t> cr;
						CollectReferencedTables(cond.get(), cr);
						if (cr.count(proj->table_index.index) != 0) {
							chain_refs_proj = true;
							break;
						}
					}
					if (!chain_refs_proj &&
					    (s_op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					     s_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)) {
						const auto* dj = static_cast<const LogicalDependentJoin*>(s_op);
						for (const auto& cc : dj->correlated_columns) {
							if (cc.table_index.index == proj->table_index.index) {
								chain_refs_proj = true;
								break;
							}
						}
					}
					if (!chain_refs_proj && sub_refs_proj(sub_refs_proj, s_op->children[1].get())) {
						chain_refs_proj = true;
					}
					if (chain_refs_proj) break;
				}
				if (!single_used_above && !chain_refs_proj) {
					std::map<std::pair<size_t, size_t>, Expression*> replacements;
					for (size_t i = 0; i < proj->expressions.size(); ++i) {
						replacements.emplace(
							std::make_pair(proj->table_index.index, i),
							proj->expressions[i].get());
					}
					bool all_rewritable = true;
					for (const auto& f : keep_filters) {
						if (!CanRewriteProjectionFilter(f.get(), replacements)) {
							all_rewritable = false;
							break;
						}
					}
					if (all_rewritable) {
						std::vector<std::unique_ptr<Expression>> rewritten_filters;
						rewritten_filters.reserve(keep_filters.size());
						for (const auto& f : keep_filters) {
							rewritten_filters.push_back(
								CloneExpressionWithExpressionReplacements(f.get(), replacements));
						}
						auto proj_plan = std::move(bottom_single->children[0]);
						bottom_single->children[0] = std::move(proj->children[0]);
						for (LogicalOperator* s_op : single_chain) {
							s_op->estimated_cardinality = bottom_single->children[0]->estimated_cardinality;
						}
						std::set<size_t> saved_anc = ancestor_referenced_tables_;
						for (const auto& pe : proj->expressions) {
							if (pe) CollectReferencedTables(pe.get(), ancestor_referenced_tables_);
						}
						proj->children[0] = Rewrite(
							MakeFilterNode(std::move(join_plan), std::move(rewritten_filters)));
						ancestor_referenced_tables_ = std::move(saved_anc);
						proj_plan->estimated_cardinality = proj->children[0]->estimated_cardinality;
						return proj_plan;
					}
				}
			}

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
				!static_cast<const LogicalDependentJoin*>(inner_op)->has_branch_guard;
			auto has_top_spine_limit = [](const LogicalOperator* sub) noexcept -> bool {
				while (sub != nullptr) {
					if (sub->type == LogicalOperatorType::LOGICAL_LIMIT) return true;
					if ((sub->type == LogicalOperatorType::LOGICAL_PROJECTION ||
					     sub->type == LogicalOperatorType::LOGICAL_FILTER ||
					     sub->type == LogicalOperatorType::LOGICAL_ORDER ||
					     sub->type == LogicalOperatorType::LOGICAL_DISTINCT) &&
					    sub->children.size() == 1) {
						sub = sub->children[0].get();
						continue;
					}
					break;
				}
				return false;
			};
			const bool inner_is_nongated_cross =
				inner_is_cross &&
				inner_op->children.size() == 2 &&
				inner_op->children[0] && inner_op->children[1] &&
				has_top_spine_limit(inner_op->children[1].get()) &&
				!IsDummyRootedGateSubtree(inner_op->children[1].get()) &&
				!SubtreeIsPullUpEmpty(inner_op->children[1].get());
			bool can_push_inner_left = false;
			bool can_push_inner_right = false;
			bool other_side_can_filter_rows = false;
			if (inner_op && inner_op->children.size() == 2 && inner_op->children[0] && inner_op->children[1]) {
				if (inner_is_cross) {
					can_push_inner_left = true;
					can_push_inner_right = true;
					other_side_can_filter_rows = true;
				} else if (inner_is_join) {
					const auto* ij = static_cast<const LogicalComparisonJoin*>(inner_op);
					if (!ij->dependent) {
						if (ij->join_type == JOIN_INNER) {
							can_push_inner_left = true;
							can_push_inner_right = true;
							other_side_can_filter_rows = true;
						} else if (ij->join_type == JOIN_LEFT) {
							can_push_inner_left = true;
						} else if ((ij->join_type == JOIN_SEMI || ij->join_type == JOIN_ANTI) &&
								   (!ij->null_keys_match || inner_is_delim_join)) {
							can_push_inner_left = true;
							other_side_can_filter_rows = true;
						}
					}
				}
			}
			if (other_side_can_filter_rows && !chain_all_safe) {
				can_push_inner_left = inner_is_nongated_cross;
				can_push_inner_right = false;
			}
			if (can_push_inner_left || can_push_inner_right) {
				std::set<size_t> inner_left_tables;
				std::set<size_t> inner_right_tables;
				CollectOutputTables(inner_op->children[0].get(), inner_left_tables);
				CollectOutputTables(inner_op->children[1].get(), inner_right_tables);
				const bool inner_is_plain_inner_join =
					inner_is_join &&
					!static_cast<const LogicalComparisonJoin*>(inner_op)->dependent &&
					!static_cast<const LogicalComparisonJoin*>(inner_op)->null_keys_match &&
					static_cast<const LogicalComparisonJoin*>(inner_op)->join_type == JOIN_INNER;
				const bool allow_throwing_on_left =
					!other_side_can_filter_rows ||
					inner_is_nongated_cross ||
					(inner_is_unguarded_delim_join && chain_all_safe) ||
					(inner_is_plain_inner_join && chain_all_safe &&
					 inner_op->children[1]->estimated_cardinality > 0 &&
					 !SubtreeIsStaticallyEmpty(inner_op->children[1].get()) &&
					 !SubtreeIsPullUpEmpty(inner_op->children[1].get()) &&
					 !IsDummyRootedGateSubtree(inner_op->children[1].get()));
				const bool allow_throwing_on_right =
					!other_side_can_filter_rows ||
					(inner_is_plain_inner_join && chain_all_safe &&
					 inner_op->children[0]->estimated_cardinality > 0 &&
					 !SubtreeIsStaticallyEmpty(inner_op->children[0].get()) &&
					 !SubtreeIsPullUpEmpty(inner_op->children[0].get()) &&
					 !IsDummyRootedGateSubtree(inner_op->children[0].get()));
				size_t left_matches = 0;
				size_t right_matches = 0;
				for (const auto& f : keep_filters) {
					const bool f_safe = IsGuaranteedNonThrowingPushExpr(f.get());
					std::set<size_t> refs;
					CollectReferencedTables(f.get(), refs);
					bool touches_single = false;
					std::set<size_t> non_single;
					for (size_t t : refs) {
						if (chain_single_tables.count(t)) {
							touches_single = true;
						} else {
							non_single.insert(t);
						}
					}
					if (!touches_single || non_single.empty()) {
						continue;
					}
					if (can_push_inner_left && (allow_throwing_on_left || f_safe) &&
						IsSubset(non_single, inner_left_tables)) {
						++left_matches;
					} else if (can_push_inner_right && (allow_throwing_on_right || f_safe) &&
							   IsSubset(non_single, inner_right_tables)) {
						++right_matches;
					}
				}
				if (left_matches > 0 || right_matches > 0) {
					const size_t target_side = (left_matches >= right_matches && left_matches > 0) ? 0 : 1;
					const bool allow_throwing =
						(target_side == 0) ? allow_throwing_on_left : allow_throwing_on_right;
					std::set<size_t> target_tables =
						(target_side == 0) ? inner_left_tables : inner_right_tables;
					target_tables.insert(chain_single_tables.begin(), chain_single_tables.end());
					std::vector<std::unique_ptr<Expression>> pushed_filters;
					std::vector<std::unique_ptr<Expression>> remaining_filters;
					for (auto& f : keep_filters) {
						std::set<size_t> refs;
						CollectReferencedTables(f.get(), refs);
						if (!refs.empty() && IsSubset(refs, target_tables) &&
							(allow_throwing || IsGuaranteedNonThrowingPushExpr(f.get()))) {
							pushed_filters.push_back(std::move(f));
						} else {
							remaining_filters.push_back(std::move(f));
						}
					}
					auto inner_plan = std::move(bottom_single->children[0]);
					bottom_single->children[0] = std::move(inner_plan->children[target_side]);
					const size_t base_card = bottom_single->children[0]->estimated_cardinality;
					for (LogicalOperator* s_op : single_chain) {
						s_op->estimated_cardinality = base_card;
					}
					inner_plan->children[target_side] =
						Rewrite(MakeFilterNode(std::move(join_plan), std::move(pushed_filters)));
					if (remaining_filters.empty()) {
						return inner_plan;
					}
					return Rewrite(MakeFilterNode(std::move(inner_plan), std::move(remaining_filters)));
				}
			}
		}
		if (join->join_type == JOIN_INNER && !join->null_keys_match) {
			for (auto& expression : keep_filters) {
				join->conditions.push_back(std::move(expression));
			}
			return join_plan;
		}
		return MakeFilterNode(std::move(join_plan), std::move(keep_filters));
	}

    if (child->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        child->children.size() == 1 &&
        child->children[0]) {
        return PushIntoProjection(std::move(plan));
    }

    if (child->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
        child->children.size() == 1 &&
        child->children[0]) {
        return PushIntoAggregate(std::move(plan));
    }

    if (child->type == LogicalOperatorType::LOGICAL_SET_OPERATION &&
        child->children.size() == 2 &&
        child->children[0] &&
        child->children[1]) {
        return PushIntoSetOperation(std::move(plan));
    }

    if ((child->type == LogicalOperatorType::LOGICAL_ORDER ||
         child->type == LogicalOperatorType::LOGICAL_DISTINCT ||
         child->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS) &&
        child->children.size() == 1 &&
        child->children[0]) {
        auto wrapper_plan = std::move(child);
        std::set<size_t> child_tables;
        CollectOutputTables(wrapper_plan->children[0].get(), child_tables);

        std::set<std::pair<size_t, size_t>> distinct_bindings;
        bool check_distinct_keys = false;
        if (wrapper_plan->type == LogicalOperatorType::LOGICAL_DISTINCT) {
            const auto& distinct = static_cast<const LogicalDistinct&>(*wrapper_plan);
            if (!distinct.expressions.empty()) {
                check_distinct_keys = true;
                for (const auto& de : distinct.expressions) {
                    if (de && de->type == ExpressionType::BOUND_COLUMN_REF) {
                        const auto* cr = static_cast<const BoundColumnRefExpression*>(de.get());
                        distinct_bindings.insert({cr->binding.table_index.index, cr->binding.column_index.index});
                    }
                }
            }
        }

        std::function<bool(const Expression*)> cols_in_distinct = [&](const Expression* e) -> bool {
            if (!e) return true;
            switch (e->type) {
                case ExpressionType::BOUND_COLUMN_REF: {
                    const auto* cr = static_cast<const BoundColumnRefExpression*>(e);
                    return distinct_bindings.count({cr->binding.table_index.index, cr->binding.column_index.index}) > 0;
                }
                case ExpressionType::BOUND_FUNCTION: {
                    const auto* fn = static_cast<const BoundFunctionExpression*>(e);
                    for (const auto& ch : fn->children) if (!cols_in_distinct(ch.get())) return false;
                    return cols_in_distinct(fn->filter_expr.get());
                }
                case ExpressionType::BOUND_AGGREGATE: {
                    const auto* agg = static_cast<const BoundAggregateExpression*>(e);
                    for (const auto& ch : agg->children) if (!cols_in_distinct(ch.get())) return false;
                    if (!cols_in_distinct(agg->filter_expr.get())) return false;
                    for (const auto& ok : agg->order_by) if (!cols_in_distinct(ok.expr.get())) return false;
                    for (const auto& da : agg->direct_args) if (!cols_in_distinct(da.get())) return false;
                    return true;
                }
                case ExpressionType::BOUND_CONJUNCTION: {
                    const auto* conj = static_cast<const BoundConjunctionExpression*>(e);
                    for (const auto& ch : conj->children) if (!cols_in_distinct(ch.get())) return false;
                    return true;
                }
                case ExpressionType::BOUND_CASE: {
                    const auto* c = static_cast<const BoundCaseExpression*>(e);
                    for (const auto& chk : c->case_checks) {
                        if (!cols_in_distinct(chk.when_expr.get()) || !cols_in_distinct(chk.then_expr.get())) return false;
                    }
                    return cols_in_distinct(c->else_expr.get());
                }
                case ExpressionType::BOUND_CAST:
                    return cols_in_distinct(static_cast<const BoundCastExpression*>(e)->child.get());
                case ExpressionType::BOUND_SUBQUERY: {
                    const auto* sq = static_cast<const BoundSubqueryExpression*>(e);
                    for (const auto& ch : sq->children) if (!cols_in_distinct(ch.get())) return false;
                    return true;
                }
                default:
                    return true;
            }
        };

        std::vector<std::unique_ptr<Expression>> keep_filters;
        std::vector<std::unique_ptr<Expression>> push_filters;
        for (auto& expression : filter->expressions) {
            std::set<size_t> referenced_tables;
            CollectReferencedTables(expression.get(), referenced_tables);
            const bool distinct_ok = !check_distinct_keys || cols_in_distinct(expression.get());
            if (distinct_ok && !referenced_tables.empty() && IsSubset(referenced_tables, child_tables)) {
                push_filters.push_back(std::move(expression));
            } else {
                keep_filters.push_back(std::move(expression));
            }
        }

        if (!push_filters.empty()) {
            wrapper_plan->children[0] = Rewrite(MakeFilterNode(std::move(wrapper_plan->children[0]), std::move(push_filters)));
            wrapper_plan->estimated_cardinality = wrapper_plan->children[0]->estimated_cardinality;
        }
        if (keep_filters.empty()) {
            return wrapper_plan;
        }
        return MakeFilterNode(std::move(wrapper_plan), std::move(keep_filters));
    }

    if (child->type == LogicalOperatorType::LOGICAL_WINDOW &&
        child->children.size() == 1 &&
        child->children[0]) {
        auto* win = static_cast<LogicalWindow*>(child.get());
        if (win->window_exprs.size() == 1) {
            std::string wfn = win->window_exprs[0].function_name;
            std::transform(wfn.begin(), wfn.end(), wfn.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (wfn == "row_number" || (!win->orders.empty() && (wfn == "rank" || wfn == "dense_rank"))) {
                auto unwrap_cast = [](const Expression* e) -> const Expression* {
                    while (e) {
                        if (e->type == ExpressionType::BOUND_CAST) {
                            const auto* cast = static_cast<const BoundCastExpression*>(e);
                            const auto kid = cast->bound_fn.native_kernel_id;
                            if (kid == yaap::core::NativeKernelId::kCastIntToInt ||
                                kid == yaap::core::NativeKernelId::kCastIntToDec ||
                                kid == yaap::core::NativeKernelId::kCastIntToFloat) {
                                e = cast->child.get();
                                continue;
                            }
                            break;
                        }
                        if (e->type == ExpressionType::BOUND_FUNCTION) {
                            const auto* fn = static_cast<const BoundFunctionExpression*>(e);
                            if (fn->children.size() == 1 && core::IsNumericCoercionCastName(fn->function_name)) {
                                e = fn->children[0].get();
                                continue;
                            }
                        }
                        break;
                    }
                    return e;
                };
                auto parse_pos_int = [](const BoundConstantExpression* c, int64_t& out) -> bool {
                    if (!c || c->IsNull() || IsParamConstant(c)) {
                        return false;
                    }
                    if (c->val.HasInt64()) {
                        out = c->val.GetInt64();
                        return true;
                    }
                    const std::string& txt = c->Text();
                    if (txt.empty()) {
                        return false;
                    }
                    char* end = nullptr;
                    errno = 0;
                    long long val = std::strtoll(txt.c_str(), &end, 10);
                    if (errno != 0 || end == txt.c_str() || *end != '\0') {
                        return false;
                    }
                    out = static_cast<int64_t>(val);
                    return true;
                };
                for (const auto& expr : filter->expressions) {
                    if (!expr || expr->type != ExpressionType::BOUND_FUNCTION) {
                        continue;
                    }
                    const auto* fn = static_cast<const BoundFunctionExpression*>(expr.get());
                    if (fn->children.size() != 2) {
                        continue;
                    }
                    const Expression* lhs = unwrap_cast(fn->children[0].get());
                    const Expression* rhs = unwrap_cast(fn->children[1].get());
                    const BoundColumnRefExpression* col = nullptr;
                    const BoundConstantExpression* con = nullptr;
                    bool col_on_left = true;
                    if (lhs && rhs &&
                        lhs->type == ExpressionType::BOUND_COLUMN_REF &&
                        rhs->type == ExpressionType::BOUND_CONSTANT) {
                        col = static_cast<const BoundColumnRefExpression*>(lhs);
                        con = static_cast<const BoundConstantExpression*>(rhs);
                        col_on_left = true;
                    } else if (lhs && rhs &&
                               rhs->type == ExpressionType::BOUND_COLUMN_REF &&
                               lhs->type == ExpressionType::BOUND_CONSTANT) {
                        col = static_cast<const BoundColumnRefExpression*>(rhs);
                        con = static_cast<const BoundConstantExpression*>(lhs);
                        col_on_left = false;
                    } else {
                        continue;
                    }
                    if (col->binding.table_index.index != win->table_index.index || col->binding.column_index.index != 0) {
                        continue;
                    }
                    int64_t k = 0;
                    if (!parse_pos_int(con, k)) {
                        continue;
                    }
                    int64_t eff_k = 0;
                    const std::string& op = fn->function_name;
                    if ((col_on_left && (op == "<=" || op == "=")) ||
                        (!col_on_left && (op == ">=" || op == "="))) {
                        eff_k = k;
                    } else if ((col_on_left && op == "<") || (!col_on_left && op == ">")) {
                        eff_k = k - 1;
                    } else {
                        continue;
                    }
                    if (eff_k > 0) {
                        const uint64_t lim = static_cast<uint64_t>(eff_k);
                        win->rank_limit = (win->rank_limit == 0) ? lim : std::min(win->rank_limit, lim);
                    }
                }
            }
        }

        if (!win->partitions.empty()) {
            std::vector<std::unique_ptr<Expression>> keep_filters;
            std::vector<std::unique_ptr<Expression>> push_filters;
            for (auto& expression : filter->expressions) {
                if (CanPushFilterThroughWindow(expression.get(), *win)) {
                    push_filters.push_back(std::move(expression));
                } else {
                    keep_filters.push_back(std::move(expression));
                }
            }
            if (!push_filters.empty()) {
                auto window_plan = std::move(child);
                window_plan->children[0] = Rewrite(
                    MakeFilterNode(std::move(window_plan->children[0]), std::move(push_filters)));
                window_plan->estimated_cardinality = window_plan->children[0]->estimated_cardinality;
                if (keep_filters.empty()) {
                    return window_plan;
                }
                return MakeFilterNode(std::move(window_plan), std::move(keep_filters));
            }
            filter->expressions = std::move(keep_filters);
        }
        return plan;
    }

    return plan;
}

uint32_t EstimateTypeDeformAndEvalPenalty(const core::LogicalType& t) {
    if (t.IsStringLike() ||
        t.StoragePhysicalType() == core::PhysicalType::STRING ||
        t.StoragePhysicalType() == core::PhysicalType::FIXED_BYTES) {
        return 10;
    }
    if (t.id == core::LogicalTypeId::DECIMAL ||
        t.StoragePhysicalType() == core::PhysicalType::INT128) {
        return 5;
    }
    return 1;
}

bool IsHeavyPatternOrStringFunction(const std::string& raw_name) {
    std::string n = raw_name;
    std::transform(n.begin(), n.end(), n.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return n == "~~" || n == "~~*" || n == "!~~" || n == "!~~*" ||
           n == "like" || n == "ilike" || n == "not_like" || n == "not_ilike" ||
           n == "like_escape" || n == "ilike_escape" ||
           n == "not_like_escape" || n == "not_ilike_escape" ||
           n == "substring" || n == "substr" ||
           n == "lower" || n == "upper" ||
           n == "btrim" || n == "ltrim" || n == "rtrim" || n == "trim" ||
           n == "replace" || n == "strpos" || n == "position" ||
           n == "concat" || n == "||";
}

uint32_t EstimateConjunctEvalCost(const Expression* expr) {
    if (!expr) {
        return 0;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_PARAM:
        case ExpressionType::BOUND_SQL_VALUE:
            return 1;
        case ExpressionType::BOUND_COLUMN_REF:
            return EstimateTypeDeformAndEvalPenalty(expr->return_type);
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            uint32_t cost = 2;
            if (cast->bound_fn.IsValid() &&
                cast->bound_fn.provider != core::FunctionProviderKind::NATIVE) {
                cost += 24;
            } else if (cast->return_type.IsStringLike() ||
                       (cast->child && cast->child->return_type.IsStringLike())) {
                cost += 6;
            } else if (cast->return_type.id == core::LogicalTypeId::DECIMAL ||
                       (cast->child && cast->child->return_type.id == core::LogicalTypeId::DECIMAL)) {
                cost += 4;
            }
            return cost + EstimateConjunctEvalCost(cast->child.get());
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            uint32_t cost = (conj->conjunction_kind == ConjunctionKind::OR) ? 3 : 1;
            for (const auto& ch : conj->children) {
                cost += EstimateConjunctEvalCost(ch.get());
            }
            return cost;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            uint32_t cost = 3 + EstimateConjunctEvalCost(c->else_expr.get());
            for (const auto& chk : c->case_checks) {
                cost += EstimateConjunctEvalCost(chk.when_expr.get()) +
                        EstimateConjunctEvalCost(chk.then_expr.get());
            }
            return cost;
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            const std::string& n = fn->function_name;
            uint32_t cost = 2;
            if (fn->bound_fn.IsValid() &&
                fn->bound_fn.provider != core::FunctionProviderKind::NATIVE) {
                cost += 48;
            } else if (IsHeavyPatternOrStringFunction(n)) {
                cost += 20;
            } else {
                bool any_string_arg = false;
                bool any_decimal_arg = false;
                for (const auto& ch : fn->children) {
                    if (!ch) continue;
                    if (ch->return_type.IsStringLike() ||
                        ch->return_type.StoragePhysicalType() == core::PhysicalType::STRING ||
                        ch->return_type.StoragePhysicalType() == core::PhysicalType::FIXED_BYTES) {
                        any_string_arg = true;
                    } else if (ch->return_type.id == core::LogicalTypeId::DECIMAL ||
                               ch->return_type.StoragePhysicalType() == core::PhysicalType::INT128) {
                        any_decimal_arg = true;
                    }
                }
                if (any_string_arg) {
                    cost += 6;
                } else if (any_decimal_arg) {
                    cost += 4;
                } else if (n == "*" || n == "/" || n == "%" || n == "+" || n == "-") {
                    cost += 1;
                }
                if (n == "<" || n == "<=" || n == ">" || n == ">=") {
                    cost += 1;
                } else if (n == "<>" || n == "!=" || n == "is_not_null") {
                    cost += 2;
                }
            }
            for (const auto& ch : fn->children) {
                cost += EstimateConjunctEvalCost(ch.get());
            }
            return cost;
        }
        default:
            return 8;
    }
}

void OrderFilterConjunctsInPlan(LogicalOperator* op) {
    if (!op) {
        return;
    }
    auto sort_vec = [](std::vector<std::unique_ptr<Expression>>& exprs) {
        if (exprs.size() <= 1) {
            return;
        }
        struct RankedConjunct {
            std::unique_ptr<Expression> expr;
            bool may_throw = false;
            uint32_t cost = 0;
        };
        std::vector<RankedConjunct> ranked;
        ranked.reserve(exprs.size());
        for (auto& e : exprs) {
            const bool may_throw = ExprMayThrow(e.get());
            const uint32_t cost = EstimateConjunctEvalCost(e.get());
            ranked.push_back(RankedConjunct{std::move(e), may_throw, cost});
        }
        /* Keep all potentially throwing predicates after non-throwing predicates
         * so non-throwing guards always execute first, and order predicates within
         * each group by estimated evaluation cost (matching PostgreSQL's
         * order_qual_clauses) while preserving relative order on ties. */
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const RankedConjunct& a, const RankedConjunct& b) {
                             if (a.may_throw != b.may_throw) {
                                 return !a.may_throw;
                             }
                             return a.cost < b.cost;
                         });
        for (size_t i = 0; i < ranked.size(); ++i) {
            exprs[i] = std::move(ranked[i].expr);
        }
    };
    if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
        sort_vec(static_cast<LogicalFilter*>(op)->expressions);
    } else if (op->type == LogicalOperatorType::LOGICAL_GET) {
        sort_vec(static_cast<LogicalGet*>(op)->filters);
    }
    for (auto& ch : op->children) {
        OrderFilterConjunctsInPlan(ch.get());
    }
}

void PropagateEmptySubtreesIfSafe(LogicalOperator* op) {
    if (!op) {
        return;
    }
    for (auto& ch : op->children) {
        PropagateEmptySubtreesIfSafe(ch.get());
    }
    auto is_authoritative_empty_gate = [](const LogicalOperator* side) {
        return side &&
               SubtreeIsStaticallyEmpty(side) &&
               IsSubplanGuaranteedNonThrowing(side) &&
               IsDummyRootedGateSubtree(side);
    };
    auto is_pullup_empty_vs_dummy_gate = [](const LogicalOperator* empty_side,
                                            const LogicalOperator* gate_side) {
        return empty_side && gate_side &&
               SubtreeIsPlanTimePullUpEmpty(empty_side) &&
               IsSubplanGuaranteedNonThrowing(empty_side) &&
               IsDummyRootedGateSubtree(gate_side);
    };
    if (op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
        op->children.size() == 2 && op->children[0] && op->children[1]) {
        const bool c0_auth_empty = is_authoritative_empty_gate(op->children[0].get());
        const bool c1_auth_empty = is_authoritative_empty_gate(op->children[1].get());
        const bool pullup_kills_gate =
            is_pullup_empty_vs_dummy_gate(op->children[0].get(), op->children[1].get()) ||
            is_pullup_empty_vs_dummy_gate(op->children[1].get(), op->children[0].get());
        if (c0_auth_empty || c1_auth_empty || pullup_kills_gate) {
            ForceSubtreeScansEmpty(op->children[0].get(), /*preserve_limit_barrier=*/false,
                                   /*clear_onetime_gates=*/pullup_kills_gate);
            ForceSubtreeScansEmpty(op->children[1].get(), /*preserve_limit_barrier=*/false,
                                   /*clear_onetime_gates=*/pullup_kills_gate);
            op->estimated_cardinality = 0;
        } else if (SubtreeIsStaticallyEmpty(op->children[0].get()) ||
                   SubtreeIsStaticallyEmpty(op->children[1].get())) {
            const bool plan_empty =
                SubtreeIsPlanTimePullUpEmpty(op->children[0].get()) ||
                SubtreeIsPlanTimePullUpEmpty(op->children[1].get());
            ForceSubtreeScansEmptyIfSafe(op->children[0].get(), !plan_empty);
            ForceSubtreeScansEmptyIfSafe(op->children[1].get(), !plan_empty);
            op->estimated_cardinality = 0;
        }
    } else if ((op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
                op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
               op->children.size() == 2 && op->children[0] && op->children[1]) {
        auto* j = static_cast<LogicalComparisonJoin*>(op);
        const bool is_correlated_pullup_empty_outer =
            (op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
             op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
            SubtreeIsPullUpEmpty(j->children[0].get()) &&
            IsSubplanGuaranteedNonThrowing(j->children[0].get());
        if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) {
            const bool c0_auth_empty =
                is_authoritative_empty_gate(j->children[0].get()) ||
                is_correlated_pullup_empty_outer;
            const bool c1_auth_empty =
                !j->dependent && is_authoritative_empty_gate(j->children[1].get());
            if (c0_auth_empty || c1_auth_empty) {
                ForceSubtreeScansEmpty(j->children[0].get());
                ForceSubtreeScansEmpty(j->children[1].get());
                op->estimated_cardinality = 0;
            } else if (SubtreeIsStaticallyEmpty(op)) {
                ForceSubtreeScansEmptyIfSafe(j->children[0].get());
                ForceSubtreeScansEmptyIfSafe(j->children[1].get());
                op->estimated_cardinality = 0;
            }
        } else if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
                   j->join_type == JOIN_SINGLE || j->join_type == JOIN_MARK) {
            if (is_authoritative_empty_gate(j->children[0].get()) ||
                is_correlated_pullup_empty_outer) {
                ForceSubtreeScansEmpty(j->children[0].get());
                if (!j->dependent || is_correlated_pullup_empty_outer) {
                    ForceSubtreeScansEmpty(j->children[1].get());
                } else {
                    ForceSubtreeScansEmptyIfSafe(j->children[1].get());
                }
                op->estimated_cardinality = 0;
            } else if (SubtreeIsStaticallyEmpty(j->children[0].get())) {
                ForceSubtreeScansEmptyIfSafe(j->children[1].get());
                op->estimated_cardinality = 0;
            }
        } else if (j->join_type == JOIN_RIGHT) {
            if (is_authoritative_empty_gate(j->children[1].get())) {
                ForceSubtreeScansEmpty(j->children[0].get());
                ForceSubtreeScansEmpty(j->children[1].get());
                op->estimated_cardinality = 0;
            } else if (SubtreeIsStaticallyEmpty(j->children[1].get())) {
                ForceSubtreeScansEmptyIfSafe(j->children[0].get());
                op->estimated_cardinality = 0;
            }
        }
    }
}

std::unique_ptr<LogicalOperator> FilterPushdown::Optimize(std::unique_ptr<LogicalOperator> plan) {
    if (!plan) {
        return nullptr;
    }
    const bool is_root_call = (optimize_depth_ == 0);
    std::set<size_t> saved_anc = ancestor_referenced_tables_;
    ++optimize_depth_;
    struct OptimizeScopeGuard {
        size_t& depth;
        std::set<size_t>& anc;
        std::set<size_t> prev_anc;
        ~OptimizeScopeGuard() {
            --depth;
            anc = std::move(prev_anc);
        }
    } opt_guard{optimize_depth_, ancestor_referenced_tables_, std::move(saved_anc)};

    if (is_root_call) {
        ancestor_referenced_tables_.clear();
        next_free_table_index_ = FindMaxTableIndexInPlan(plan.get()) + 1024;
        const LogicalOperator* root_prod = UnwrapPositionalOutputProducer(plan.get());
        if (root_prod &&
            root_prod->type != LogicalOperatorType::LOGICAL_PROJECTION &&
            root_prod->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
            CollectOutputTables(plan.get(), ancestor_referenced_tables_);
        }
    } else {
        next_free_table_index_ =
            std::max(next_free_table_index_, FindMaxTableIndexInPlan(plan.get()) + 1024);
    }
    FoldConstantNullExpressionsInPlan(plan.get());
    PruneConstantOrderKeysInPlan(plan);
    CheckMarkToSemi(plan.get(), {});
    plan = Rewrite(std::move(plan));
    PropagateEmptySubtreesIfSafe(plan.get());
    OrderFilterConjunctsInPlan(plan.get());
    return plan;
}

} // namespace yaap
