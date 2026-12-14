#include "functions/kernels/comparison_common.hpp"
#include "util/bitmask_util.hpp"
#include "util/simd_dispatch.hpp"

#include <type_traits>
#include <utility>

namespace yaap::core::kernels {

using namespace detail;

namespace {

template <typename CmpOp>
struct SwapCmpOpTrait {
	using Swapped = CmpOp;
};
template <> struct SwapCmpOpTrait<LtOp> { using Swapped = GtOp; };
template <> struct SwapCmpOpTrait<LeOp> { using Swapped = GeOp; };
template <> struct SwapCmpOpTrait<GtOp> { using Swapped = LtOp; };
template <> struct SwapCmpOpTrait<GeOp> { using Swapped = LeOp; };

template <typename CmpOp, typename T>
inline uint16_t
SelectDenseBitmaskChunk(const InputView<T> &l,
						const InputView<T> &r,
						uint16_t n,
						uint16_t *__restrict out_sel) noexcept
{
	const T *__restrict lp = l.data;
	const T *__restrict rp = r.data;
	const EvalValidityMask *__restrict lv = l.validity;
	const EvalValidityMask *__restrict rv = r.validity;
	const bool l_const = l.is_const;
	const bool r_const = r.is_const;
	const bool l_has_nulls = l.has_nulls;
	const bool r_has_nulls = r.has_nulls;
	const T lc = l.const_val;
	const T rc = r.const_val;
	uint16_t out_n = 0;

	for (uint16_t base = 0, w = 0; base < n; base += 64u, ++w)
	{
		const uint16_t lim = std::min<uint16_t>(64u, static_cast<uint16_t>(n - base));
		uint64_t mask = 0;
		if (!l_const && r_const)
			mask = CompareConstToMask64<CmpOp, T>(lp + base, rc, lim);
		else if (l_const && !r_const)
			mask = CompareConstToMask64<typename SwapCmpOpTrait<CmpOp>::Swapped, T>(rp + base, lc, lim);
		else
			mask = CompareVarToMask64<CmpOp, T>(lp + base, rp + base, lim);

		if (l_has_nulls)
			mask &= lv->words[w];
		if (r_has_nulls)
			mask &= rv->words[w];
		bitmask_util::ExtractMask64ToSel(mask, base, lim, out_sel, out_n);
	}
	return out_n;
}

template <typename T>
inline uint16_t
SelectDenseBitmaskDispatch(CmpKind kind,
						   const InputView<T> &l,
						   const InputView<T> &r,
						   uint16_t n,
						   uint16_t *__restrict out_sel) noexcept
{
	switch (kind)
	{
		case CmpKind::EQ: return SelectDenseBitmaskChunk<EqOp, T>(l, r, n, out_sel);
		case CmpKind::NE: return SelectDenseBitmaskChunk<NeOp, T>(l, r, n, out_sel);
		case CmpKind::LT: return SelectDenseBitmaskChunk<LtOp, T>(l, r, n, out_sel);
		case CmpKind::LE: return SelectDenseBitmaskChunk<LeOp, T>(l, r, n, out_sel);
		case CmpKind::GT: return SelectDenseBitmaskChunk<GtOp, T>(l, r, n, out_sel);
		case CmpKind::GE: return SelectDenseBitmaskChunk<GeOp, T>(l, r, n, out_sel);
		default:          return 0;
	}
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskI32Hot(CmpKind kind,
						 const InputView<int32_t> &l,
						 const InputView<int32_t> &r,
						 uint16_t n,
						 uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<int32_t>(kind, l, r, n, out_sel);
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskU32Hot(CmpKind kind,
						 const InputView<uint32_t> &l,
						 const InputView<uint32_t> &r,
						 uint16_t n,
						 uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<uint32_t>(kind, l, r, n, out_sel);
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskI64Hot(CmpKind kind,
						 const InputView<int64_t> &l,
						 const InputView<int64_t> &r,
						 uint16_t n,
						 uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<int64_t>(kind, l, r, n, out_sel);
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskF64Hot(CmpKind kind,
						 const InputView<double> &l,
						 const InputView<double> &r,
						 uint16_t n,
						 uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<double>(kind, l, r, n, out_sel);
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskU8Hot(CmpKind kind,
						const InputView<uint8_t> &l,
						const InputView<uint8_t> &r,
						uint16_t n,
						uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<uint8_t>(kind, l, r, n, out_sel);
}

template <typename CmpOp, typename T>
inline uint16_t
SelectCmpOpViews(EvalCtx &ctx,
				 EvalBatch &batch,
				 const InputView<T> &l,
				 const InputView<T> &r,
				 uint16_t *out_sel)
{
	if (l.is_const && r.is_const)
	{
		if (l.is_const_null || r.is_const_null)
			return 0;
		return CmpOp::Apply(l.const_val, r.const_val) != 0
			? CopyActiveRowsForSelect(ctx, batch, out_sel)
			: 0;
	}
	if (l.is_const_null || r.is_const_null)
		return 0;

	const T *__restrict lp = l.data;
	const T *__restrict rp = r.data;
	const EvalValidityMask *__restrict lv = l.validity;
	const EvalValidityMask *__restrict rv = r.validity;
	uint16_t out_n = 0;

	if (batch.IsDenseFlat(ctx))
		return SelectDenseBitmaskChunk<CmpOp, T>(l, r, batch.physical_count, out_sel);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l.is_const ? false : (l.has_nulls && lv->row_is_null(row));
		const bool rn = r.is_const ? false : (r.has_nulls && rv->row_is_null(row));
		if (ln || rn)
			return;
		const T lval = l.is_const ? l.const_val : lp[row];
		const T rval = r.is_const ? r.const_val : rp[row];
		if (CmpOp::Apply(lval, rval))
			out_sel[out_n++] = row;
	});
	return out_n;
}

template <typename T>
inline uint16_t
SelectStandardCmpViews(CmpKind kind,
					   EvalCtx &ctx,
					   EvalBatch &batch,
					   const InputView<T> &l,
					   const InputView<T> &r,
					   uint16_t *out_sel)
{
	if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int32_t> ||
				  std::is_same_v<T, uint32_t> || std::is_same_v<T, int64_t> ||
				  std::is_same_v<T, double>)
	{
		if (batch.IsDenseFlat(ctx) &&
			!(l.is_const && r.is_const) &&
			!l.is_const_null &&
			!r.is_const_null)
		{
			if constexpr (std::is_same_v<T, uint8_t>)
				return SelectDenseBitmaskU8Hot(kind, l, r, batch.physical_count, out_sel);
			else if constexpr (std::is_same_v<T, int32_t>)
				return SelectDenseBitmaskI32Hot(kind, l, r, batch.physical_count, out_sel);
			else if constexpr (std::is_same_v<T, uint32_t>)
				return SelectDenseBitmaskU32Hot(kind, l, r, batch.physical_count, out_sel);
			else if constexpr (std::is_same_v<T, int64_t>)
				return SelectDenseBitmaskI64Hot(kind, l, r, batch.physical_count, out_sel);
			else
				return SelectDenseBitmaskF64Hot(kind, l, r, batch.physical_count, out_sel);
		}
	}
	switch (kind)
	{
		case CmpKind::EQ: return SelectCmpOpViews<EqOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::NE: return SelectCmpOpViews<NeOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::LT: return SelectCmpOpViews<LtOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::LE: return SelectCmpOpViews<LeOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::GT: return SelectCmpOpViews<GtOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::GE: return SelectCmpOpViews<GeOp, T>(ctx, batch, l, r, out_sel);
		default:          return 0;
	}
}

template <typename IntT, PhysicalType ExpectedBank>
uint16_t
IntCmpSelectFn(EvalCtx &ctx,
			   EvalBatch &batch,
			   const SerializedExprStep &step,
			   const ExprProgram &program,
			   uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);

	const bool standard_cmp = (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT);
	if (standard_cmp &&
		lhs_op.BankType() == ExpectedBank &&
		rhs_op.BankType() == ExpectedBank)
	{
		const InputView<IntT> l = ExtractInputView<IntT>(arena, lhs_op, batch.physical_count);
		const InputView<IntT> r = ExtractInputView<IntT>(arena, rhs_op, batch.physical_count);
		return SelectStandardCmpViews<IntT>(kind, ctx, batch, l, r, out_sel);
	}

	if (!arena.IsConstant(lhs_op.slot)) EnsureMaterializedFlat(arena, lhs_op);
	if (!arena.IsConstant(rhs_op.slot)) EnsureMaterializedFlat(arena, rhs_op);
	return SelectScalarCmpPair<IntT>(
		ctx, batch, step, program, kind,
		[&](uint16_t row) -> IntT { return static_cast<IntT>(ReadIntFromOperandRow(arena, lhs_op, row)); },
		[&](uint16_t row) -> IntT { return static_cast<IntT>(ReadIntFromOperandRow(arena, rhs_op, row)); },
		[](IntT l, IntT r) -> int { return (l > r) - (l < r); },
		out_sel);
}

template <typename FloatT, bool (*IsNanFn)(FloatT), int (*CmpPgFn)(FloatT, FloatT)>
uint16_t
FloatCmpSelectFn(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program,
				 uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;

	const InputView<FloatT> l = ExtractInputView<FloatT>(arena, lhs_op, count);
	const InputView<FloatT> r = ExtractInputView<FloatT>(arena, rhs_op, count);

	if (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT &&
		(batch.IsDenseForArithmetic(ctx) || (l.is_const && r.is_const)))
	{
		const bool l_has_nan = l.is_const
			? (!l.is_const_null && IsNanFn(l.const_val))
			: BatchHasAnyNan(l.data, count);
		const bool r_has_nan = r.is_const
			? (!r.is_const_null && IsNanFn(r.const_val))
			: BatchHasAnyNan(r.data, count);
		if (YAAP_LIKELY(!l_has_nan && !r_has_nan))
			return SelectStandardCmpViews<FloatT>(kind, ctx, batch, l, r, out_sel);
	}

	return SelectCmpScalarFromViews<FloatT>(ctx, batch, l, r, kind, CmpPgFn, out_sel);
}

}  // namespace

namespace detail {

uint16_t CmpU8SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return IntCmpSelectFn<uint8_t, PhysicalType::INT8>(ctx, batch, step, program, out_sel);
}
uint16_t CmpI16SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return IntCmpSelectFn<int16_t, PhysicalType::INT16>(ctx, batch, step, program, out_sel);
}
uint16_t CmpI32SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return IntCmpSelectFn<int32_t, PhysicalType::INT32>(ctx, batch, step, program, out_sel);
}
uint16_t CmpI64SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return IntCmpSelectFn<int64_t, PhysicalType::INT64>(ctx, batch, step, program, out_sel);
}
uint16_t CmpU32SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return IntCmpSelectFn<uint32_t, PhysicalType::UINT32>(ctx, batch, step, program, out_sel);
}
uint16_t CmpF32SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return FloatCmpSelectFn<float, FloatIsNanBits, CompareFloatPg>(ctx, batch, step, program, out_sel);
}
uint16_t CmpF64SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return FloatCmpSelectFn<double, DoubleIsNanBits, CompareDoublePg>(ctx, batch, step, program, out_sel);
}

}  // namespace detail

}  // namespace yaap::core::kernels
