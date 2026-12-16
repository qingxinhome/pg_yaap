#include "optimizer/analysis/expression_properties.hpp"

#include "optimizer/analysis/binding_analysis.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <utility>

namespace yaap {

namespace {

bool
IsKnownStringType(core::LogicalType type) noexcept
{
	return type.IsStringLike() ||
		   type.id == core::LogicalTypeId::TINYINT ||
		   (type.id == core::LogicalTypeId::EXTERNAL &&
			type.physical_type == core::PhysicalType::FIXED_BYTES);
}

bool
HasNonNumericChar(const std::string &s) noexcept
{
	if (s.empty())
		return true;
	for (unsigned char ch : s)
	{
		if (!std::isdigit(ch) && ch != '.' && ch != '+' && ch != '-' && ch != 'e' && ch != 'E')
			return true;
	}
	return false;
}

std::string
TrimTrailingSpaces(const std::string &s)
{
	size_t end = s.size();
	while (end > 0 && s[end - 1] == ' ')
		--end;
	return s.substr(0, end);
}

bool
CanFoldStaticComparison(const BoundFunctionExpression *fn,
						const BoundConstantExpression *c0,
						const BoundConstantExpression *c1,
						std::string &out_s0,
						std::string &out_s1)
{
	if (fn->bound_fn.IsValid() && fn->bound_fn.provider != core::FunctionProviderKind::NATIVE)
		return false;
	const core::LogicalType types[4] = {
		fn->children[0]->return_type,
		fn->children[1]->return_type,
		c0->return_type,
		c1->return_type,
	};
	for (const auto &t : types)
	{
		if (t.IsStringLike() && !t.SupportsByteHashEq())
			return false;
	}
	const bool trim0 = fn->children[0]->return_type.TrimsTrailingSpaces() ||
					   c0->return_type.TrimsTrailingSpaces();
	const bool trim1 = fn->children[1]->return_type.TrimsTrailingSpaces() ||
					   c1->return_type.TrimsTrailingSpaces();
	out_s0 = trim0 ? TrimTrailingSpaces(c0->Text()) : c0->Text();
	out_s1 = trim1 ? TrimTrailingSpaces(c1->Text()) : c1->Text();
	return true;
}

}  // namespace

bool
IsParamConstant(const BoundConstantExpression *c) noexcept
{
	return c != nullptr && !c->IsNull() && c->Text().size() >= 6 &&
		   c->Text().compare(0, 6, "param$") == 0;
}

bool
IsNullConstantExpr(const Expression *expr) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	return c->IsNull() && !IsParamConstant(c);
}

bool
IsNanConstant(const BoundConstantExpression *c) noexcept
{
	return c != nullptr && !c->IsNull() &&
		   (c->Text() == "NaN" || c->Text() == "nan" || c->Text() == "NAN");
}

bool
TryGetBoolConstantValue(const Expression *expr, bool &out) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (c->IsNull() || IsParamConstant(c) || c->return_type.id != core::LogicalTypeId::BOOLEAN)
		return false;
	if (c->val.HasInt64())
	{
		out = (c->val.GetInt64() != 0);
		return true;
	}
	const std::string &t = c->Text();
	if (t == "true" || t == "TRUE" || t == "t" || t == "1")
	{
		out = true;
		return true;
	}
	if (t == "false" || t == "FALSE" || t == "f" || t == "0")
	{
		out = false;
		return true;
	}
	return false;
}

bool
TryParseStrictInt64(const std::string &s, int64_t &out) noexcept
{
	if (s.empty())
		return false;
	size_t start = 0;
	if (s[0] == '-')
	{
		if (s.size() == 1)
			return false;
		start = 1;
	}
	for (size_t i = start; i < s.size(); ++i)
	{
		if (!std::isdigit(static_cast<unsigned char>(s[i])))
			return false;
	}
	char *end = nullptr;
	errno = 0;
	const long long val = std::strtoll(s.c_str(), &end, 10);
	if (errno != 0 || end == nullptr || *end != '\0')
		return false;
	out = static_cast<int64_t>(val);
	return true;
}

bool
TryExtractConstNonNegInt64(const Expression *expr, int64_t &out) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (c->IsNull() || IsParamConstant(c))
		return false;
	if (c->val.HasInt64())
	{
		out = c->val.GetInt64();
		return out >= 0;
	}
	const std::string &s = c->Text();
	if (s.empty())
		return false;
	for (unsigned char ch : s)
	{
		if (!std::isdigit(ch))
			return false;
	}
	char *end = nullptr;
	errno = 0;
	const long long parsed = std::strtoll(s.c_str(), &end, 10);
	if (errno != 0 || end == s.c_str() || (end != nullptr && *end != '\0') || parsed < 0)
		return false;
	out = static_cast<int64_t>(parsed);
	return true;
}

bool
IsZeroOrNullOffsetExpr(const Expression *expr) noexcept
{
	if (expr == nullptr)
		return true;
	if (expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (IsParamConstant(c))
		return false;
	if (c->IsNull())
		return true;
	int64_t v = -1;
	return TryExtractConstNonNegInt64(expr, v) && v == 0;
}

bool
IsConstFalseOrNullFilterExpr(const Expression *expr) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (IsParamConstant(c))
		return false;
	if (c->IsNull())
		return true;
	if (c->return_type.id == core::LogicalTypeId::BOOLEAN)
	{
		if (c->val.HasInt64())
			return c->val.GetInt64() == 0;
		const std::string &t = c->Text();
		return t == "false" || t == "FALSE" || t == "f" || t == "0";
	}
	return false;
}

const BoundConstantExpression *
UnwrapConstantExpr(const Expression *expr) noexcept
{
	while (expr != nullptr)
	{
		if (expr->type == ExpressionType::BOUND_CONSTANT)
			return static_cast<const BoundConstantExpression *>(expr);
		if (expr->type == ExpressionType::BOUND_CAST)
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			const auto kid = cast->bound_fn.native_kernel_id;
			if (kid == core::NativeKernelId::kCastReinterpret ||
				kid == core::NativeKernelId::kCastBpcharTrim)
			{
				expr = cast->child.get();
				continue;
			}
			if (cast->child &&
				cast->child->return_type.IsIntegral() &&
				cast->return_type.IsIntegral() &&
				cast->child->return_type.id != core::LogicalTypeId::BOOLEAN &&
				cast->return_type.id != core::LogicalTypeId::BOOLEAN)
			{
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
				if (widening)
				{
					expr = cast->child.get();
					continue;
				}
			}
			return nullptr;
		}
		if (expr->type == ExpressionType::BOUND_FUNCTION)
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->children.size() == 1 && core::IsStringCastFunctionName(fn->function_name))
			{
				expr = fn->children[0].get();
				continue;
			}
		}
		return nullptr;
	}
	return nullptr;
}

bool
IsExpressionStaticallyTrue(const Expression *expr)
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->function_name != "=" || fn->children.size() != 2)
		return false;
	const auto *c0 = UnwrapConstantExpr(fn->children[0].get());
	const auto *c1 = UnwrapConstantExpr(fn->children[1].get());
	if (!c0 || !c1 || c0->IsNull() || c1->IsNull() ||
		IsParamConstant(c0) || IsParamConstant(c1) ||
		IsNanConstant(c0) || IsNanConstant(c1))
	{
		return false;
	}
	std::string s0, s1;
	if (!CanFoldStaticComparison(fn, c0, c1, s0, s1))
		return false;
	return s0 == s1;
}

bool
IsExpressionStaticallyFalse(const Expression *expr)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONSTANT)
		return IsConstFalseOrNullFilterExpr(expr);
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind == ConjunctionKind::AND)
		{
			for (const auto &ch : conj->children)
			{
				if (IsExpressionStaticallyFalse(ch.get()))
					return true;
			}
			return false;
		}
		if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty())
		{
			for (const auto &ch : conj->children)
			{
				if (!IsExpressionStaticallyFalse(ch.get()))
					return false;
			}
			return true;
		}
		return false;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->children.size() != 2)
		return false;
	const auto *c0 = UnwrapConstantExpr(fn->children[0].get());
	const auto *c1 = UnwrapConstantExpr(fn->children[1].get());
	if (!c0 || !c1 || c0->IsNull() || c1->IsNull() ||
		IsParamConstant(c0) || IsParamConstant(c1) ||
		IsNanConstant(c0) || IsNanConstant(c1))
	{
		return false;
	}
	std::string s0, s1;
	if (!CanFoldStaticComparison(fn, c0, c1, s0, s1))
		return false;
	if (fn->function_name == "=")
	{
		int64_t v0 = 0, v1 = 0;
		if (TryParseStrictInt64(c0->Text(), v0) && TryParseStrictInt64(c1->Text(), v1))
			return v0 != v1;
		const bool both_string_types =
			IsKnownStringType(c0->return_type) && IsKnownStringType(c1->return_type);
		if (both_string_types || HasNonNumericChar(c0->Text()) || HasNonNumericChar(c1->Text()))
			return s0 != s1;
		return false;
	}
	if (fn->function_name == "<>" || fn->function_name == "!=")
		return s0 == s1;
	return false;
}

bool
HasContradictoryConjuncts(const std::vector<std::unique_ptr<Expression>> &exprs)
{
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

	std::function<bool(const Expression *)> visit = [&](const Expression *e) -> bool {
		if (!e)
			return false;
		if (IsExpressionStaticallyFalse(e))
			return true;
		if (e->type == ExpressionType::BOUND_CONJUNCTION)
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
			if (conj->conjunction_kind == ConjunctionKind::AND)
			{
				for (const auto &ch : conj->children)
				{
					if (visit(ch.get()))
						return true;
				}
			}
			return false;
		}
		if (e->type != ExpressionType::BOUND_FUNCTION)
			return false;
		const auto *fn = static_cast<const BoundFunctionExpression *>(e);
		if (fn->children.size() != 2 || !fn->children[0] || !fn->children[1])
			return false;
		const BoundColumnRefExpression *col = nullptr;
		const BoundConstantExpression *con = nullptr;
		std::string op = fn->function_name;
		if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF)
		{
			col = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
			con = UnwrapConstantExpr(fn->children[1].get());
		}
		else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF)
		{
			col = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
			con = UnwrapConstantExpr(fn->children[0].get());
			if (op == "<") op = ">";
			else if (op == "<=") op = ">=";
			else if (op == ">") op = "<";
			else if (op == ">=") op = "<=";
		}
		if (!col || !con || IsParamConstant(con) || IsNanConstant(con))
			return false;
		const bool is_cross_width_int_cmp =
			col->return_type.IsIntegral() && con->return_type.IsIntegral() &&
			col->return_type.id != core::LogicalTypeId::BOOLEAN &&
			con->return_type.id != core::LogicalTypeId::BOOLEAN;
		if (fn->bound_fn.IsValid() &&
			fn->bound_fn.provider != core::FunctionProviderKind::NATIVE &&
			!is_cross_width_int_cmp)
		{
			return false;
		}
		if (con->IsNull())
		{
			return op == "=" || op == "<>" || op == "!=" ||
				   op == "<" || op == "<=" || op == ">" || op == ">=";
		}
		const auto key = std::make_pair(col->binding.table_index.index, col->binding.column_index.index);
		if (col->return_type.IsIntegral())
		{
			int64_t cv = 0;
			if (!TryParseStrictInt64(con->Text(), cv))
				return false;
			auto &b = int_bounds[key];
			if (op == "=")
			{
				if (b.has_eq && b.eq_val != cv) return true;
				b.has_eq = true;
				b.eq_val = cv;
			}
			else if (op == "<>" || op == "!=")
			{
				b.ne_vals.push_back(cv);
			}
			else if (op == "<")
			{
				if (cv == std::numeric_limits<int64_t>::min()) return true;
				b.max_incl = b.has_max ? std::min(b.max_incl, cv - 1) : (cv - 1);
				b.has_max = true;
			}
			else if (op == "<=")
			{
				b.max_incl = b.has_max ? std::min(b.max_incl, cv) : cv;
				b.has_max = true;
			}
			else if (op == ">")
			{
				if (cv == std::numeric_limits<int64_t>::max()) return true;
				b.min_incl = b.has_min ? std::max(b.min_incl, cv + 1) : (cv + 1);
				b.has_min = true;
			}
			else if (op == ">=")
			{
				b.min_incl = b.has_min ? std::max(b.min_incl, cv) : cv;
				b.has_min = true;
			}
			else
			{
				return false;
			}
			if (b.has_min && b.has_max && b.min_incl > b.max_incl) return true;
			if (b.has_eq)
			{
				if ((b.has_min && b.eq_val < b.min_incl) || (b.has_max && b.eq_val > b.max_incl))
					return true;
				for (int64_t nv : b.ne_vals)
				{
					if (nv == b.eq_val) return true;
				}
			}
			if (b.has_min && b.has_max && b.min_incl == b.max_incl)
			{
				for (int64_t nv : b.ne_vals)
				{
					if (nv == b.min_incl) return true;
				}
			}
			return false;
		}
		if (IsKnownStringType(col->return_type) && col->return_type.SupportsByteHashEq() &&
			!col->return_type.TrimsTrailingSpaces() && !con->return_type.TrimsTrailingSpaces())
		{
			auto &b = str_bounds[key];
			if (op == "=")
			{
				if (b.has_eq && b.eq_val != con->Text()) return true;
				b.has_eq = true;
				b.eq_val = con->Text();
			}
			else if (op == "<>" || op == "!=")
			{
				b.ne_vals.push_back(con->Text());
			}
			else
			{
				return false;
			}
			if (b.has_eq)
			{
				for (const auto &nv : b.ne_vals)
				{
					if (nv == b.eq_val) return true;
				}
			}
		}
		return false;
	};

	for (const auto &expr : exprs)
	{
		if (visit(expr.get()))
			return true;
	}
	return false;
}

bool
ExprMayThrow(const Expression *expr) noexcept
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->bound_fn.IsValid())
			{
				if (fn->bound_fn.provider != core::FunctionProviderKind::NATIVE ||
					fn->bound_fn.properties.can_throw_on_active_row)
				{
					return true;
				}
			}
			for (const auto &ch : fn->children)
			{
				if (ExprMayThrow(ch.get()))
					return true;
			}
			return ExprMayThrow(fn->filter_expr.get());
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			if (!cast->try_cast && cast->bound_fn.IsValid())
			{
				if (cast->bound_fn.provider != core::FunctionProviderKind::NATIVE ||
					cast->bound_fn.properties.can_throw_on_active_row)
				{
					return true;
				}
			}
			return ExprMayThrow(cast->child.get());
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
			{
				if (ExprMayThrow(ch.get()))
					return true;
			}
			return false;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (ExprMayThrow(chk.when_expr.get()) || ExprMayThrow(chk.then_expr.get()))
					return true;
			}
			return ExprMayThrow(c->else_expr.get());
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &ch : agg->children)
			{
				if (ExprMayThrow(ch.get()))
					return true;
			}
			return ExprMayThrow(agg->filter_expr.get());
		}
		default:
			return false;
	}
}

bool
IsGuaranteedNonThrowingOptimizerExpr(const Expression *expr) noexcept
{
	return core::IsGuaranteedNonThrowingExpr(
		expr, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
}

bool
ExpressionReferencesOnlyAllowedTables(const Expression *expression,
									  const std::set<size_t> &allowed_tables)
{
	if (!expression)
		return true;
	std::set<size_t> referenced_tables;
	CollectReferencedTables(expression, referenced_tables);
	for (auto table_index : referenced_tables)
	{
		if (allowed_tables.find(table_index) == allowed_tables.end())
			return false;
	}
	return true;
}

bool
ExpressionReferencesAnyAllowedTable(const Expression *expression,
									const std::set<size_t> &allowed_tables)
{
	if (!expression || allowed_tables.empty())
		return false;
	std::set<size_t> referenced_tables;
	CollectReferencedTables(expression, referenced_tables);
	for (auto table_index : referenced_tables)
	{
		if (allowed_tables.find(table_index) != allowed_tables.end())
			return true;
	}
	return false;
}

bool
ExpressionsReferenceOnlyAllowedTables(
	const std::vector<std::unique_ptr<Expression>> &expressions,
	const std::set<size_t> &allowed_tables)
{
	for (const auto &expression : expressions)
	{
		if (!ExpressionReferencesOnlyAllowedTables(expression.get(), allowed_tables))
			return false;
	}
	return true;
}

}  // namespace yaap
