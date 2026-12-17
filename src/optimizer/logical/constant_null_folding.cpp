#include "optimizer/logical/constant_null_folding.hpp"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "optimizer/logical/logical_utils.hpp"

namespace yaap {

namespace {

bool IsParamConstant(const BoundConstantExpression* c) {
    return c && !c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0;
}

bool IsNullConstantExpr(const Expression* expr) {
    if (!expr || expr->type != ExpressionType::BOUND_CONSTANT) {
        return false;
    }
    const auto* c = static_cast<const BoundConstantExpression*>(expr);
    return c->IsNull() && !IsParamConstant(c);
}

bool TryGetBoolConstantValue(const Expression* expr, bool& out) {
    if (!expr || expr->type != ExpressionType::BOUND_CONSTANT) {
        return false;
    }
    const auto* c = static_cast<const BoundConstantExpression*>(expr);
    if (c->IsNull() || IsParamConstant(c) || c->return_type.id != core::LogicalTypeId::BOOLEAN) {
        return false;
    }
    if (c->val.HasInt64()) {
        out = (c->val.GetInt64() != 0);
        return true;
    }
    const std::string& t = c->Text();
    if (t == "true" || t == "TRUE" || t == "t" || t == "1") {
        out = true;
        return true;
    }
    if (t == "false" || t == "FALSE" || t == "f" || t == "0") {
        out = false;
        return true;
    }
    return false;
}

bool IsNonVolatileFunction(const BoundFunctionExpression* fn) {
    if (!fn || !fn->bound_fn.IsValid()) {
        return true;
    }
    /* Match PostgreSQL's eval_const_expressions: IMMUTABLE and STABLE
     * functions are non-volatile and safe to fold/short-circuit under strict
     * NULL arguments or constant boolean short-circuits. In pg_yaap, VOLATILE
     * functions are rejected at bind time, while STABLE functions are marked
     * deterministic=false with kFuncEnvDepSessionGuc. */
    return fn->bound_fn.properties.deterministic ||
           (fn->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) != 0;
}

bool MayTriggerProsupportOnConstArg(const BoundFunctionExpression* fn) {
    if (!fn || !fn->bound_fn.IsValid() || !fn->bound_fn.properties.has_support_fn) {
        return false;
    }
    auto unwrap_const = [](const Expression* e) -> const BoundConstantExpression* {
        while (e && e->type == ExpressionType::BOUND_CAST) {
            const auto& cast = static_cast<const BoundCastExpression&>(*e);
            if (cast.bound_fn.IsNative() &&
                (cast.bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret ||
                 (cast.bound_fn.native_kernel_id == core::NativeKernelId::kCastIntToInt &&
                  cast.child &&
                  cast.child->return_type.StoragePhysicalType() <= cast.return_type.StoragePhysicalType()))) {
                e = cast.child.get();
            } else {
                break;
            }
        }
        if (e && e->type == ExpressionType::BOUND_CONSTANT) {
            return static_cast<const BoundConstantExpression*>(e);
        }
        return nullptr;
    };
    /* SupportRequestSimplify hooks (e.g. interval_support, numeric_support,
     * varchar_support) validate non-null constant arguments such as typmods at
     * plan time. Preserve the call for VerifyPgProsupportSimplify whenever any
     * non-null constant argument is present; when all arguments are variables,
     * expressions, or NULL constants, prosupport performs no typmod rejection. */
    for (const auto& ch : fn->children) {
        const auto* c = unwrap_const(ch.get());
        if (!c) {
            continue;
        }
        if (!IsParamConstant(c) && !c->IsNull() &&
            (c->return_type.IsIntegral() || c->return_type.id == core::LogicalTypeId::BOOLEAN)) {
            return true;
        }
    }
    return false;
}

bool IsPlanTimeDiscardableExpr(const Expression* expr) {
    if (!expr) {
        return true;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_COLUMN_REF:
            return true;
        case ExpressionType::BOUND_CAST:
            return IsPlanTimeDiscardableExpr(
                static_cast<const BoundCastExpression*>(expr)->child.get());
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                if (!IsPlanTimeDiscardableExpr(ch.get())) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!IsPlanTimeDiscardableExpr(chk.when_expr.get()) ||
                    !IsPlanTimeDiscardableExpr(chk.then_expr.get())) {
                    return false;
                }
            }
            return IsPlanTimeDiscardableExpr(c->else_expr.get());
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->bound_fn.IsValid() &&
                (fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0) {
                return false;
            }
            if (MayTriggerProsupportOnConstArg(fn) || !IsNonVolatileFunction(fn)) {
                return false;
            }
            if (!IsPlanTimeDiscardableExpr(fn->filter_expr.get())) {
                return false;
            }
            for (const auto& ch : fn->children) {
                if (!IsPlanTimeDiscardableExpr(ch.get())) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool IsPureFoldableExpr(const Expression* expr) {
    if (!expr) {
        return true;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_COLUMN_REF:
            return true;
        case ExpressionType::BOUND_CAST:
            return IsPureFoldableExpr(static_cast<const BoundCastExpression*>(expr)->child.get());
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                if (!IsPureFoldableExpr(ch.get())) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!IsPureFoldableExpr(chk.when_expr.get()) || !IsPureFoldableExpr(chk.then_expr.get())) {
                    return false;
                }
            }
            return IsPureFoldableExpr(c->else_expr.get());
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->winref != 0 || fn->filter_expr != nullptr) {
                return false;
            }
            if (fn->bound_fn.IsValid() &&
                (fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0) {
                return false;
            }
            if (MayTriggerProsupportOnConstArg(fn)) {
                return false;
            }
            if (!IsNonVolatileFunction(fn)) {
                return false;
            }
            for (const auto& ch : fn->children) {
                if (!IsPureFoldableExpr(ch.get())) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool IsGuaranteedNonThrowingFoldExpr(const Expression* e) noexcept {
    return core::IsGuaranteedNonThrowingExpr(
        e, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
}

bool IsBoolNotFunction(const BoundFunctionExpression* fn) {
    if (!fn || fn->children.size() != 1 || fn->winref != 0 || fn->filter_expr != nullptr) {
        return false;
    }
    if (fn->bound_fn.IsValid() &&
        fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
        fn->bound_fn.native_kernel_id == core::NativeKernelId::kBoolNot) {
        return true;
    }
    return fn->function_name == "bool_not" || fn->function_name == "not";
}

bool IsNonStrictFunctionName(const std::string& raw_name) {
    std::string name = raw_name;
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name == "is_null" || name == "is_not_null" ||
           name == "is_false" || name == "is_not_false" ||
           name == "is_true" || name == "is_not_true" ||
           name == "is_unknown" || name == "is_not_unknown" ||
           name == "is_distinct" || name == "is_not_distinct" ||
           name == "is_distinct_from" || name == "is_not_distinct_from" ||
           name == "coalesce" || name == "nullif" ||
           name == "greatest" || name == "least" ||
           name == "concat" || name == "concat_ws" ||
           name == "and" || name == "or" ||
           name == "in" || name == "not_in" || name == "in_const_set" ||
           name == "array_agg" || name == "string_agg";
}

bool IsStrictComparisonName(const std::string& n) {
    return n == "=" || n == "<>" || n == "!=" ||
           n == "<" || n == "<=" || n == ">" || n == ">=";
}

bool IsStrictFoldableFunction(const BoundFunctionExpression* fn) {
    if (!fn || fn->winref != 0 || fn->filter_expr != nullptr) {
        return false;
    }
    if (IsNonStrictFunctionName(fn->function_name)) {
        return false;
    }
    if (IsStrictComparisonName(fn->function_name)) {
        return IsNonVolatileFunction(fn) && !MayTriggerProsupportOnConstArg(fn);
    }
    if (!fn->return_type.IsValid()) {
        return false;
    }
    if (fn->bound_fn.IsValid()) {
        if (!IsNonVolatileFunction(fn) ||
            !fn->bound_fn.properties.default_null_behavior ||
            MayTriggerProsupportOnConstArg(fn)) {
            return false;
        }
        if (fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
            fn->bound_fn.native_kernel_id == core::NativeKernelId::kInConstSet) {
            return false;
        }
        return true;
    }
    const std::string& n = fn->function_name;
    return n == "+" || n == "-" || n == "*" || n == "/" || n == "%" ||
           n == "||" || n == "unary_minus" || n == "unary_plus";
}

bool CanAdoptFoldedReturnType(const core::LogicalType& src, const core::LogicalType& dst) {
    if (!src.IsValid() || !dst.IsValid() ||
        src.StoragePhysicalType() != dst.StoragePhysicalType() ||
        src.TrimsTrailingSpaces() != dst.TrimsTrailingSpaces()) {
        return false;
    }
    if (src == dst) {
        return true;
    }
    return src.id == core::LogicalTypeId::DECIMAL &&
           dst.id == core::LogicalTypeId::DECIMAL &&
           src.scale == dst.scale &&
           src.collation_tag == dst.collation_tag;
}

std::unique_ptr<BoundConstantExpression> MakeFoldedConst(core::Value v,
                                                         bool runtime_derived = false,
                                                         bool from_not_null_test = false) {
    auto c = std::make_unique<BoundConstantExpression>(std::move(v));
    c->runtime_derived = runtime_derived;
    c->from_not_null_test = from_not_null_test;
    return c;
}

bool IsRuntimeDerivedConst(const Expression* e) noexcept {
    return e && e->type == ExpressionType::BOUND_CONSTANT &&
           static_cast<const BoundConstantExpression*>(e)->runtime_derived;
}

bool IsFromNotNullTestConst(const Expression* e) noexcept {
    return e && e->type == ExpressionType::BOUND_CONSTANT &&
           static_cast<const BoundConstantExpression*>(e)->from_not_null_test;
}

void MarkConstRuntimeDerived(Expression* e, bool runtime_derived) noexcept {
    if (runtime_derived && e && e->type == ExpressionType::BOUND_CONSTANT) {
        auto* c = static_cast<BoundConstantExpression*>(e);
        c->runtime_derived = true;
        c->from_not_null_test = false;
    }
}

void AdoptFoldedReturnType(std::unique_ptr<Expression>& e, const core::LogicalType& dst) {
    if (!e || !dst.IsValid()) {
        return;
    }
    e->return_type = dst;
    if (e->type == ExpressionType::BOUND_CONSTANT) {
        static_cast<BoundConstantExpression*>(e.get())->val.SetType(dst);
    }
}

bool ExprReferencesTableSet(const Expression* expr,
                            const std::set<size_t>& tables) {
    if (!expr || tables.empty()) {
        return false;
    }
    std::set<size_t> refs;
    CollectReferencedTables(const_cast<Expression*>(expr), refs);
    for (size_t t : refs) {
        if (tables.count(t) > 0) {
            return true;
        }
    }
    return false;
}

bool IsProvablySafeSingleSubplan(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    if (op->type == LogicalOperatorType::LOGICAL_DUMMY) {
        return true;
    }
    if (op->type == LogicalOperatorType::LOGICAL_PROJECTION && op->children.size() == 1) {
        const auto* proj = static_cast<const LogicalProjection*>(op);
        for (const auto& e : proj->expressions) {
            if (!IsPureFoldableExpr(e.get()) || !IsGuaranteedNonThrowingFoldExpr(e.get())) {
                return false;
            }
        }
        return IsProvablySafeSingleSubplan(proj->children[0].get());
    }
    return false;
}

void CollectSubplanTableIndices(const LogicalOperator* op,
                                std::set<size_t>& out) {
    if (!op) {
        return;
    }
    CollectOutputTables(const_cast<LogicalOperator*>(op), out);
    for (const auto& ch : op->children) {
        CollectSubplanTableIndices(ch.get(), out);
    }
}

void CollectUnsafeSingleJoinTables(const LogicalOperator* op,
                                   std::set<size_t>& out) {
    if (!op) {
        return;
    }
    if ((op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
         op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
         op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
        op->children.size() >= 2) {
        const auto* j = static_cast<const LogicalComparisonJoin*>(op);
        if (j->join_type == JOIN_SINGLE && !IsProvablySafeSingleSubplan(j->children[1].get())) {
            CollectSubplanTableIndices(j->children[1].get(), out);
        }
    }
    for (const auto& ch : op->children) {
        CollectUnsafeSingleJoinTables(ch.get(), out);
    }
}

void FoldConstantNullExprImpl(std::unique_ptr<Expression>& expr,
                              bool in_filter_truth_context,
                              const std::set<size_t>& unsafe_single_tables);

void FoldNotIntoExpr(std::unique_ptr<Expression>& out_expr,
                     std::unique_ptr<Expression> child,
                     bool in_filter_truth_context,
                     const std::set<size_t>& unsafe_single_tables) {
    if (!child) {
        return;
    }
    if (IsNullConstantExpr(child.get())) {
        out_expr = MakeFoldedConst(
            core::Value::Null(core::LogicalType::Boolean()),
            IsRuntimeDerivedConst(child.get()));
        return;
    }
    bool bval = false;
    if (TryGetBoolConstantValue(child.get(), bval)) {
        out_expr = MakeFoldedConst(
            core::Value::Boolean(!bval),
            IsRuntimeDerivedConst(child.get()),
            IsFromNotNullTestConst(child.get()));
        return;
    }
    if (child->type == ExpressionType::BOUND_CONJUNCTION) {
        auto* inner_conj = static_cast<BoundConjunctionExpression*>(child.get());
        if (inner_conj->conjunction_kind == ConjunctionKind::NOT && inner_conj->children.size() == 1) {
            out_expr = std::move(inner_conj->children[0]);
            return;
        }
        if ((inner_conj->conjunction_kind == ConjunctionKind::OR ||
             inner_conj->conjunction_kind == ConjunctionKind::AND) &&
            !inner_conj->children.empty()) {
            const ConjunctionKind flipped = (inner_conj->conjunction_kind == ConjunctionKind::OR)
                                                ? ConjunctionKind::AND
                                                : ConjunctionKind::OR;
            auto rebuilt = std::make_unique<BoundConjunctionExpression>(flipped);
            rebuilt->children.reserve(inner_conj->children.size());
            for (auto& sub : inner_conj->children) {
                auto neg = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::NOT);
                neg->children.push_back(std::move(sub));
                rebuilt->children.push_back(std::move(neg));
            }
            out_expr = std::move(rebuilt);
            FoldConstantNullExprImpl(out_expr, in_filter_truth_context, unsafe_single_tables);
            return;
        }
    } else if (child->type == ExpressionType::BOUND_FUNCTION) {
        auto* inner_fn = static_cast<BoundFunctionExpression*>(child.get());
        if (IsBoolNotFunction(inner_fn)) {
            out_expr = std::move(inner_fn->children[0]);
            return;
        }
    }
    if (out_expr && out_expr->type == ExpressionType::BOUND_CONJUNCTION) {
        auto* conj = static_cast<BoundConjunctionExpression*>(out_expr.get());
        conj->children.clear();
        conj->children.push_back(std::move(child));
    } else if (out_expr && out_expr->type == ExpressionType::BOUND_FUNCTION) {
        auto* fn = static_cast<BoundFunctionExpression*>(out_expr.get());
        fn->children.clear();
        fn->children.push_back(std::move(child));
    }
}

void FoldConstantNullExprImpl(std::unique_ptr<Expression>& expr,
                              bool in_filter_truth_context,
                              const std::set<size_t>& unsafe_single_tables) {
    if (!expr) {
        return;
    }
    auto finalize_truth_context = [&]() {
        if (in_filter_truth_context && IsNullConstantExpr(expr.get())) {
            const bool rd = IsRuntimeDerivedConst(expr.get());
            expr = MakeFoldedConst(core::Value::Boolean(false), rd);
        }
    };
    struct TruthContextGuard {
        decltype(finalize_truth_context)& fn;
        ~TruthContextGuard() { fn(); }
    } truth_guard{finalize_truth_context};
    switch (expr->type) {
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expr.get());
            FoldConstantNullExprImpl(cast->child, /*in_filter_truth_context=*/false, unsafe_single_tables);
            if (IsNullConstantExpr(cast->child.get()) && cast->return_type.IsValid()) {
                expr = MakeFoldedConst(
                    core::Value::Null(cast->return_type),
                    IsRuntimeDerivedConst(cast->child.get()));
            }
            return;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expr.get());
            for (auto& chk : c->case_checks) {
                FoldConstantNullExprImpl(chk.when_expr, /*in_filter_truth_context=*/true, unsafe_single_tables);
                FoldConstantNullExprImpl(chk.then_expr, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            FoldConstantNullExprImpl(c->else_expr, /*in_filter_truth_context=*/false, unsafe_single_tables);
            std::vector<CaseCheck> kept_checks;
            kept_checks.reserve(c->case_checks.size());
            bool saw_runtime_when = false;
            for (auto& chk : c->case_checks) {
                if (IsNullConstantExpr(chk.when_expr.get())) {
                    saw_runtime_when = saw_runtime_when || IsRuntimeDerivedConst(chk.when_expr.get());
                    continue;
                }
                bool bval = false;
                if (TryGetBoolConstantValue(chk.when_expr.get(), bval)) {
                    saw_runtime_when = saw_runtime_when || IsRuntimeDerivedConst(chk.when_expr.get());
                    if (!bval) {
                        continue;
                    }
                    MarkConstRuntimeDerived(chk.then_expr.get(), saw_runtime_when);
                    c->else_expr = std::move(chk.then_expr);
                    break;
                }
                kept_checks.push_back(std::move(chk));
            }
            if (!kept_checks.empty() && c->return_type.IsValid() &&
                (c->else_expr == nullptr || IsNullConstantExpr(c->else_expr.get()))) {
                bool all_null_non_throwing = true;
                for (const auto& chk : kept_checks) {
                    if (!IsNullConstantExpr(chk.then_expr.get()) ||
                        !IsPureFoldableExpr(chk.when_expr.get()) ||
                        !IsGuaranteedNonThrowingFoldExpr(chk.when_expr.get()) ||
                        ExprReferencesTableSet(chk.when_expr.get(), unsafe_single_tables)) {
                        all_null_non_throwing = false;
                        break;
                    }
                }
                if (all_null_non_throwing) {
                    expr = MakeFoldedConst(
                        core::Value::Null(c->return_type),
                        /*runtime_derived=*/true);
                    return;
                }
            }
            if (kept_checks.empty()) {
                if (c->else_expr) {
                    const bool rd = saw_runtime_when || IsRuntimeDerivedConst(c->else_expr.get());
                    if (CanAdoptFoldedReturnType(c->else_expr->return_type, c->return_type)) {
                        auto folded = std::move(c->else_expr);
                        AdoptFoldedReturnType(folded, c->return_type);
                        MarkConstRuntimeDerived(folded.get(), rd);
                        expr = std::move(folded);
                        return;
                    }
                    if (IsNullConstantExpr(c->else_expr.get()) && c->return_type.IsValid()) {
                        expr = MakeFoldedConst(core::Value::Null(c->return_type), rd);
                        return;
                    }
                    if (c->return_type.IsValid()) {
                        kept_checks.push_back(CaseCheck{
                            std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)),
                            MakeFoldedConst(core::Value::Null(c->return_type), rd)});
                    }
                } else if (c->return_type.IsValid()) {
                    expr = MakeFoldedConst(core::Value::Null(c->return_type), saw_runtime_when);
                    return;
                }
            }
            c->case_checks = std::move(kept_checks);
            return;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<BoundAggregateExpression*>(expr.get());
            for (auto& ch : agg->children) {
                FoldConstantNullExprImpl(ch, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            FoldConstantNullExprImpl(agg->filter_expr, /*in_filter_truth_context=*/true, unsafe_single_tables);
            return;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<BoundFunctionExpression*>(expr.get());
            if (fn->winref != 0 || fn->filter_expr != nullptr) {
                return;
            }
            for (auto& ch : fn->children) {
                FoldConstantNullExprImpl(ch, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            const bool is_coalesce =
                (fn->function_name == "coalesce") ||
                (fn->bound_fn.IsValid() &&
                 fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
                 fn->bound_fn.native_kernel_id == core::NativeKernelId::kCoalesce);
            if (is_coalesce) {
                std::vector<std::unique_ptr<Expression>> kept;
                kept.reserve(fn->children.size());
                bool dropped_runtime_null = false;
                for (auto& ch : fn->children) {
                    if (IsNullConstantExpr(ch.get())) {
                        dropped_runtime_null =
                            dropped_runtime_null || IsRuntimeDerivedConst(ch.get());
                        continue;
                    }
                    const bool is_non_null_const =
                        ch && ch->type == ExpressionType::BOUND_CONSTANT &&
                        !IsParamConstant(static_cast<const BoundConstantExpression*>(ch.get())) &&
                        !IsRuntimeDerivedConst(ch.get());
                    kept.push_back(std::move(ch));
                    if (is_non_null_const) {
                        break;
                    }
                }
                if (kept.empty()) {
                    if (fn->return_type.IsValid()) {
                        expr = MakeFoldedConst(
                            core::Value::Null(fn->return_type), dropped_runtime_null);
                    }
                    return;
                }
                if (kept.size() == 1 && kept[0] &&
                    CanAdoptFoldedReturnType(kept[0]->return_type, fn->return_type)) {
                    auto folded = std::move(kept[0]);
                    AdoptFoldedReturnType(folded, fn->return_type);
                    MarkConstRuntimeDerived(folded.get(), dropped_runtime_null);
                    expr = std::move(folded);
                    return;
                }
                const bool shrunk = (kept.size() != fn->children.size());
                fn->children = std::move(kept);
                if (shrunk && !fn->bound_fn.signature.arg_types.empty()) {
                    fn->bound_fn.signature.arg_types.clear();
                    fn->bound_fn.signature.arg_types.reserve(fn->children.size());
                    for (const auto& ch : fn->children) {
                        fn->bound_fn.signature.arg_types.push_back(
                            ch ? ch->return_type : core::LogicalType::Invalid());
                    }
                }
                return;
            }
            if (fn->children.size() == 1 && fn->children[0]) {
                if (IsBoolNotFunction(fn)) {
                    auto child = std::move(fn->children[0]);
                    FoldNotIntoExpr(expr, std::move(child), in_filter_truth_context, unsafe_single_tables);
                    return;
                }
                if (fn->children[0]->type == ExpressionType::BOUND_CONSTANT) {
                    const auto* c = static_cast<const BoundConstantExpression*>(fn->children[0].get());
                    if (!IsParamConstant(c)) {
                        const bool rd = c->runtime_derived;
                        if (fn->function_name == "is_null" || fn->function_name == "is_unknown") {
                            expr = MakeFoldedConst(core::Value::Boolean(c->IsNull()), rd);
                            return;
                        }
                        if (fn->function_name == "is_not_null" || fn->function_name == "is_not_unknown") {
                            expr = MakeFoldedConst(core::Value::Boolean(!c->IsNull()), rd);
                            return;
                        }
                        if (fn->function_name == "is_false" || fn->function_name == "is_not_false") {
                            const bool invert = (fn->function_name == "is_not_false");
                            if (c->IsNull()) {
                                expr = MakeFoldedConst(core::Value::Boolean(invert), rd);
                                return;
                            }
                            bool bval = false;
                            if (TryGetBoolConstantValue(c, bval)) {
                                expr = MakeFoldedConst(
                                    core::Value::Boolean(invert ? bval : !bval), rd);
                                return;
                            }
                        }
                        if (fn->function_name == "is_true" || fn->function_name == "is_not_true") {
                            const bool invert = (fn->function_name == "is_not_true");
                            if (c->IsNull()) {
                                expr = MakeFoldedConst(core::Value::Boolean(invert), rd);
                                return;
                            }
                            bool bval = false;
                            if (TryGetBoolConstantValue(c, bval)) {
                                expr = MakeFoldedConst(
                                    core::Value::Boolean(invert ? !bval : bval), rd);
                                return;
                            }
                        }
                    }
                }
            }
            if (fn->function_name == "=" &&
                fn->return_type.id == core::LogicalTypeId::BOOLEAN &&
                fn->children.size() == 2 &&
                fn->children[0] && fn->children[1] &&
                fn->children[0]->type == ExpressionType::BOUND_CONSTANT &&
                fn->children[1]->type == ExpressionType::BOUND_CONSTANT &&
                (!fn->bound_fn.IsValid() ||
                 fn->bound_fn.provider == core::FunctionProviderKind::NATIVE) &&
                IsNonVolatileFunction(fn) &&
                !(fn->bound_fn.IsValid() &&
                  (fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0)) {
                const auto* c0 = static_cast<const BoundConstantExpression*>(fn->children[0].get());
                const auto* c1 = static_cast<const BoundConstantExpression*>(fn->children[1].get());
                auto is_param_or_nan = [](const BoundConstantExpression* c) noexcept -> bool {
                    if (c->IsNull()) return true;
                    const std::string& t = c->Text();
                    if (t.size() >= 6 && t.compare(0, 6, "param$") == 0) return true;
                    return t == "NaN" || t == "nan" || t == "NAN";
                };
                auto is_reflexive_native_scalar_type = [](const core::LogicalType& t) noexcept -> bool {
                    switch (t.id) {
                        case core::LogicalTypeId::BOOLEAN:
                        case core::LogicalTypeId::TINYINT:
                        case core::LogicalTypeId::SMALLINT:
                        case core::LogicalTypeId::INTEGER:
                        case core::LogicalTypeId::BIGINT:
                        case core::LogicalTypeId::HUGEINT:
                        case core::LogicalTypeId::UINTEGER:
                        case core::LogicalTypeId::REAL:
                        case core::LogicalTypeId::DOUBLE:
                        case core::LogicalTypeId::DECIMAL:
                        case core::LogicalTypeId::DATE:
                        case core::LogicalTypeId::TIME:
                        case core::LogicalTypeId::TIMESTAMP:
                        case core::LogicalTypeId::TIMESTAMPTZ:
                        case core::LogicalTypeId::TIMETZ:
                        case core::LogicalTypeId::INTERVAL:
                        case core::LogicalTypeId::UUID:
                        case core::LogicalTypeId::VARBINARY:
                            return true;
                        case core::LogicalTypeId::VARCHAR:
                        case core::LogicalTypeId::BPCHAR:
                            return t.SupportsByteHashEq();
                        default:
                            return false;
                    }
                };
                if (!is_param_or_nan(c0) && !is_param_or_nan(c1) &&
                    is_reflexive_native_scalar_type(c0->return_type) &&
                    c0->return_type.ExactEquals(c1->return_type) &&
                    c0->Text() == c1->Text()) {
                    expr = MakeFoldedConst(
                        core::Value::Boolean(true),
                        c0->runtime_derived || c1->runtime_derived);
                    return;
                }
            }
            if (IsStrictFoldableFunction(fn)) {
                const bool fn_has_no_exec_acl =
                    fn->bound_fn.IsValid() &&
                    (fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0;
                const bool is_nullif_eq =
                    fn->bound_fn.IsValid() &&
                    (fn->bound_fn.properties.env_deps & core::kFuncEnvDepNullIfEq) != 0;
                bool has_plan_null_arg = false;
                bool has_runtime_null_arg = false;
                bool all_non_throwing = true;
                bool all_plan_discardable = true;
                for (const auto& ch : fn->children) {
                    if (IsNullConstantExpr(ch.get())) {
                        if (IsRuntimeDerivedConst(ch.get())) {
                            has_runtime_null_arg = true;
                        } else {
                            has_plan_null_arg = true;
                        }
                    }
                    if (!IsGuaranteedNonThrowingFoldExpr(ch.get()) ||
                        ExprReferencesTableSet(ch.get(), unsafe_single_tables)) {
                        all_non_throwing = false;
                    }
                    if (!IsPlanTimeDiscardableExpr(ch.get())) {
                        all_plan_discardable = false;
                    }
                }
                const bool can_strict_fold =
                    !fn_has_no_exec_acl &&
                    (has_plan_null_arg
                         ? (is_nullif_eq ? (IsPureFoldableExpr(fn) && all_non_throwing)
                                         : all_plan_discardable)
                         : (has_runtime_null_arg &&
                            IsPureFoldableExpr(fn) &&
                            all_non_throwing));
                if (can_strict_fold) {
                    const core::LogicalType null_type = fn->return_type.IsValid()
                        ? fn->return_type
                        : core::LogicalType::Boolean();
                    const bool out_rd = !has_plan_null_arg;
                    expr = MakeFoldedConst(core::Value::Null(null_type), out_rd);
                    return;
                }
            }
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conj = static_cast<BoundConjunctionExpression*>(expr.get());
            if (conj->conjunction_kind == ConjunctionKind::NOT) {
                for (auto& ch : conj->children) {
                    FoldConstantNullExprImpl(ch, /*in_filter_truth_context=*/false, unsafe_single_tables);
                }
                if (conj->children.size() == 1) {
                    auto child = std::move(conj->children[0]);
                    FoldNotIntoExpr(expr, std::move(child), in_filter_truth_context, unsafe_single_tables);
                }
                return;
            }
            for (auto& ch : conj->children) {
                FoldConstantNullExprImpl(ch, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            const bool is_and = (conj->conjunction_kind == ConjunctionKind::AND);
            const bool short_circuit_val = !is_and; /* false for AND, true for OR */
            const bool identity_val = is_and;       /* true for AND, false for OR */
            std::vector<std::unique_ptr<Expression>> flattened;
            flattened.reserve(conj->children.size());
            for (auto& ch : conj->children) {
                if (ch && ch->type == ExpressionType::BOUND_CONJUNCTION &&
                    static_cast<BoundConjunctionExpression*>(ch.get())->conjunction_kind == conj->conjunction_kind) {
                    auto* sub = static_cast<BoundConjunctionExpression*>(ch.get());
                    for (auto& gch : sub->children) {
                        flattened.push_back(std::move(gch));
                    }
                } else {
                    flattened.push_back(std::move(ch));
                }
            }
            bool saw_plan_short_circuit = false;
            bool saw_runtime_short_circuit = false;
            bool all_pure = true;
            bool all_non_throwing = true;
            for (const auto& ch : flattened) {
                bool bval = false;
                if (TryGetBoolConstantValue(ch.get(), bval) && bval == short_circuit_val) {
                    if (IsRuntimeDerivedConst(ch.get())) {
                        saw_runtime_short_circuit = true;
                    } else {
                        saw_plan_short_circuit = true;
                    }
                }
                if (!IsPureFoldableExpr(ch.get())) {
                    all_pure = false;
                }
                if (!IsGuaranteedNonThrowingFoldExpr(ch.get()) &&
                    !IsNullConstantExpr(ch.get())) {
                    all_non_throwing = false;
                }
                if (ExprReferencesTableSet(ch.get(), unsafe_single_tables)) {
                    all_non_throwing = false;
                }
            }
            if (saw_plan_short_circuit && all_pure) {
                expr = MakeFoldedConst(core::Value::Boolean(short_circuit_val), false);
                return;
            }
            if (saw_runtime_short_circuit && all_pure && all_non_throwing) {
                expr = MakeFoldedConst(core::Value::Boolean(short_circuit_val), true);
                return;
            }
            /* PostgreSQL EEOP_BOOL_AND_STEP does NOT short-circuit on NULL: a
             * leading NULL conjunct still evaluates sibling conjuncts and raises
             * any runtime data error or scalar-subquery cardinality error. */
            if (in_filter_truth_context && (!is_and || (all_pure && all_non_throwing))) {
                for (auto& ch : flattened) {
                    if (IsNullConstantExpr(ch.get())) {
                        const bool rd = IsRuntimeDerivedConst(ch.get());
                        ch = MakeFoldedConst(core::Value::Boolean(false), rd);
                        if (is_and) {
                            if (rd) {
                                saw_runtime_short_circuit = true;
                            } else {
                                saw_plan_short_circuit = true;
                            }
                        }
                    }
                }
                if (saw_plan_short_circuit && all_pure) {
                    expr = MakeFoldedConst(core::Value::Boolean(short_circuit_val), false);
                    return;
                }
                if (saw_runtime_short_circuit && all_pure && all_non_throwing) {
                    expr = MakeFoldedConst(core::Value::Boolean(short_circuit_val), true);
                    return;
                }
            }
            std::vector<std::unique_ptr<Expression>> kept;
            kept.reserve(flattened.size());
            bool kept_null = false;
            bool stripped_runtime_identity = false;
            for (auto& ch : flattened) {
                bool bval = false;
                if (TryGetBoolConstantValue(ch.get(), bval) && bval == identity_val) {
                    stripped_runtime_identity =
                        stripped_runtime_identity || IsRuntimeDerivedConst(ch.get());
                    continue;
                }
                if (IsNullConstantExpr(ch.get())) {
                    if (kept_null) {
                        continue;
                    }
                    kept_null = true;
                }
                kept.push_back(std::move(ch));
            }
            if (kept.empty()) {
                expr = MakeFoldedConst(
                    core::Value::Boolean(identity_val), stripped_runtime_identity);
                return;
            }
            if (kept.size() == 1) {
                MarkConstRuntimeDerived(kept[0].get(), stripped_runtime_identity);
                expr = std::move(kept[0]);
                return;
            }
            conj->children = std::move(kept);
            return;
        }
        default:
            return;
    }
}

void FoldConstantNullExpressionsInSubtree(
    LogicalOperator* op,
    const std::set<size_t>& unsafe_single_tables) {
    if (!op) {
        return;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto* f = static_cast<LogicalFilter*>(op);
            for (auto& e : f->expressions) {
                FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/true, unsafe_single_tables);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            for (auto& e : get->filters) {
                FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/true, unsafe_single_tables);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* proj = static_cast<LogicalProjection*>(op);
            for (auto& e : proj->expressions) {
                FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            /* Only fold constant-NULL conditions on plain INNER joins.
             * Non-inner joins (ANTI/SEMI/MARK/OUTER, e.g. CAST(NULL AS INT) NOT IN
             * (SELECT id FROM t) lowered to JOIN_ANTI with IS NOT FALSE(NULL = id))
             * must preserve their RHS table references and null-aware semantics. */
            if (j->join_type == JOIN_INNER && !j->null_aware_mark) {
                for (auto& e : j->conditions) {
                    FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/true, unsafe_single_tables);
                }
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* agg = static_cast<LogicalAggregate*>(op);
            for (auto& e : agg->groups) {
                FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            for (auto& e : agg->expressions) {
                FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            auto* ord = static_cast<LogicalOrder*>(op);
            for (auto& node : ord->orders) {
                FoldConstantNullExprImpl(node.expression, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* win = static_cast<LogicalWindow*>(op);
            for (auto& e : win->partitions) {
                FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            for (auto& node : win->orders) {
                FoldConstantNullExprImpl(node.expression, /*in_filter_truth_context=*/false, unsafe_single_tables);
            }
            for (auto& wexpr : win->window_exprs) {
                for (auto& arg : wexpr.args) {
                    FoldConstantNullExprImpl(arg, /*in_filter_truth_context=*/false, unsafe_single_tables);
                }
                FoldConstantNullExprImpl(wexpr.filter_expr, /*in_filter_truth_context=*/true, unsafe_single_tables);
            }
            break;
        }
        default:
            break;
    }
    for (auto& ch : op->children) {
        FoldConstantNullExpressionsInSubtree(ch.get(), unsafe_single_tables);
    }
}

} // namespace

void FoldConstantNullExpr(std::unique_ptr<Expression>& expr, bool in_filter_truth_context) {
    static const std::set<size_t> kEmptyTables;
    FoldConstantNullExprImpl(expr, in_filter_truth_context, kEmptyTables);
}

void FoldConstantNullExpressionsInPlan(LogicalOperator* op) {
    if (!op) {
        return;
    }
    std::set<size_t> unsafe_single_tables;
    CollectUnsafeSingleJoinTables(op, unsafe_single_tables);
    FoldConstantNullExpressionsInSubtree(op, unsafe_single_tables);
}

void PruneConstantOrderKeysInPlan(std::unique_ptr<LogicalOperator>& plan,
                                  bool under_limit_with_ties) {
    if (!plan) {
        return;
    }

    auto is_pure_constant_order_expr = [](const Expression* e) -> bool {
        if (!e || e->type != ExpressionType::BOUND_CONSTANT) {
            return false;
        }
        return !IsParamConstant(static_cast<const BoundConstantExpression*>(e));
    };

    auto try_extract_static_limit_count = [](const Expression* e,
                                             bool& out_unbounded,
                                             int64_t& out_count) -> bool {
        out_unbounded = false;
        out_count = 0;
        if (!e) {
            out_unbounded = true;
            return true;
        }
        while (e && e->type == ExpressionType::BOUND_CAST) {
            const auto& cast = static_cast<const BoundCastExpression&>(*e);
            if (cast.bound_fn.IsNative() &&
                (cast.bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret ||
                 (cast.bound_fn.native_kernel_id == core::NativeKernelId::kCastIntToInt &&
                  cast.child &&
                  cast.child->return_type.IsIntegral() &&
                  cast.return_type.IsIntegral() &&
                  cast.child->return_type.StoragePhysicalType() <=
                      cast.return_type.StoragePhysicalType()))) {
                e = cast.child.get();
            } else {
                break;
            }
        }
        if (!e || e->type != ExpressionType::BOUND_CONSTANT) {
            return false;
        }
        const auto* c = static_cast<const BoundConstantExpression*>(e);
        if (IsParamConstant(c)) {
            return false;
        }
        if (c->IsNull()) {
            out_unbounded = true;
            return true;
        }
        if (!c->return_type.IsIntegral() || !c->val.HasInt64()) {
            return false;
        }
        out_count = c->val.GetInt64();
        return true;
    };

    if (plan->type == LogicalOperatorType::LOGICAL_LIMIT) {
        auto* lim = static_cast<LogicalLimit*>(plan.get());
        if (!lim->children.empty()) {
            PruneConstantOrderKeysInPlan(lim->children[0], lim->limit_with_ties);
        }
        for (size_t i = 1; i < lim->children.size(); ++i) {
            PruneConstantOrderKeysInPlan(lim->children[i], false);
        }
        if (lim->limit_with_ties && !lim->children.empty() && lim->children[0] != nullptr) {
            std::unique_ptr<LogicalOperator>* ord_slot = &lim->children[0];
            while (*ord_slot &&
                   (*ord_slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
                   (*ord_slot)->children.size() == 1 &&
                   (*ord_slot)->children[0] != nullptr) {
                ord_slot = &(*ord_slot)->children[0];
            }
            if (*ord_slot &&
                (*ord_slot)->type == LogicalOperatorType::LOGICAL_ORDER &&
                (*ord_slot)->children.size() == 1 &&
                (*ord_slot)->children[0] != nullptr) {
                auto* ord = static_cast<LogicalOrder*>(ord_slot->get());
                bool all_pure_const = true;
                for (const auto& node : ord->orders) {
                    if (!is_pure_constant_order_expr(node.expression.get())) {
                        all_pure_const = false;
                        break;
                    }
                }
                bool unbounded = false;
                int64_t cnt = 0;
                if (all_pure_const &&
                    try_extract_static_limit_count(lim->limit_count.get(), unbounded, cnt) &&
                    (unbounded || cnt >= 0)) {
                    /* All rows are peers on pure constant sort keys:
                     * - LIMIT 0 WITH TIES -> 0 rows (same as LIMIT 0 without ORDER BY).
                     * - LIMIT N (>0) / NULL WITH TIES -> every row after OFFSET ties
                     *   with the N-th row, so all post-OFFSET rows are returned. */
                    if (unbounded || cnt > 0) {
                        lim->limit_count.reset();
                    }
                    lim->limit_with_ties = false;
                    *ord_slot = std::move(ord->children[0]);
                    if (!lim->limit_count && !lim->limit_offset && lim->children.size() == 1) {
                        plan = std::move(lim->children[0]);
                    }
                }
            }
        }
        return;
    } else if (plan->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (!plan->children.empty()) {
            PruneConstantOrderKeysInPlan(plan->children[0], under_limit_with_ties);
        }
        for (size_t i = 1; i < plan->children.size(); ++i) {
            PruneConstantOrderKeysInPlan(plan->children[i], false);
        }
    } else {
        for (auto& ch : plan->children) {
            PruneConstantOrderKeysInPlan(ch, false);
        }
    }

    if (plan->type == LogicalOperatorType::LOGICAL_ORDER) {
        auto* ord = static_cast<LogicalOrder*>(plan.get());
        bool any_const = false;
        for (const auto& node : ord->orders) {
            if (is_pure_constant_order_expr(node.expression.get())) {
                any_const = true;
                break;
            }
        }
        if (!any_const) {
            if (ord->orders.empty() &&
                !under_limit_with_ties &&
                ord->children.size() == 1 &&
                ord->children[0] != nullptr) {
                plan = std::move(ord->children[0]);
            }
            return;
        }
        std::vector<OrderByNode> kept;
        kept.reserve(ord->orders.size());
        for (auto& node : ord->orders) {
            if (!is_pure_constant_order_expr(node.expression.get())) {
                kept.push_back(std::move(node));
            }
        }
        if (!kept.empty()) {
            ord->orders = std::move(kept);
            return;
        }
        if (!under_limit_with_ties &&
            ord->children.size() == 1 &&
            ord->children[0] != nullptr) {
            plan = std::move(ord->children[0]);
        }
    }
}

} // namespace yaap
