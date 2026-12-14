#pragma once

#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace yaap::core::kernels::detail {

inline bool
DoubleIsNonFiniteBits(double d) noexcept
{
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
	return (bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL;
}

inline bool
Float32IsNonFiniteBits(float f) noexcept
{
	uint32_t bits = 0;
	std::memcpy(&bits, &f, sizeof(bits));
	return (bits & 0x7F800000U) == 0x7F800000U;
}

inline NumericWideInt
ReadWideFromOperand(const EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	if (op.BankType() == PhysicalType::INT128)
	{
		return arena.IsConstant(op.slot)
			? arena.ConstantInt128(op.slot)
			: arena.TryInt128Slot(op.slot)[row];
	}
	/* A 64-bit-bank DECIMAL keeps the meaning of -Infinity / Infinity / NaN. */
	return DecimalOperandWiden(op, ReadIntFromOperandRow(arena, op, row));
}

inline int64_t
ReadLogicalSignedInt(const EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	if (op.type.id == LogicalTypeId::TINYINT && op.BankType() == PhysicalType::INT8)
	{
		const uint8_t u = arena.IsConstant(op.slot)
			? arena.ConstantUInt8(op.slot)
			: arena.TryUInt8Slot(op.slot)[row];
		return static_cast<int64_t>(static_cast<int8_t>(u));
	}
	return ReadIntFromOperandRow(arena, op, row);
}

inline void
EmitIntConstOperand(EvalBatchArena &arena, const StepOperand &out, int64_t val, bool is_null)
{
	switch (out.BankType())
	{
		case PhysicalType::INT8:   arena.SetUInt8Constant(out.slot, static_cast<uint8_t>(val), is_null); break;
		case PhysicalType::INT16:  arena.SetInt16Constant(out.slot, static_cast<int16_t>(val), is_null); break;
		case PhysicalType::INT32:  arena.SetInt32Constant(out.slot, static_cast<int32_t>(val), is_null); break;
		case PhysicalType::UINT32: arena.SetUInt32Constant(out.slot, static_cast<uint32_t>(val), is_null); break;
		case PhysicalType::INT128: arena.SetInt128Constant(out.slot, WideIntFromInt64(val), is_null); break;
		default:                   arena.SetInt64Constant(out.slot, val, is_null); break;
	}
}

struct IntSlotWriter {
	uint8_t *u8 = nullptr;
	int16_t *i16 = nullptr;
	int32_t *i32 = nullptr;
	uint32_t *u32 = nullptr;
	int64_t *i64 = nullptr;

	void Init(EvalBatchArena &arena, const StepOperand &out)
	{
		arena.ClearConstant(out.slot);
		switch (out.BankType())
		{
			case PhysicalType::INT8:   u8 = arena.EnsureUInt8Slot(out.slot); break;
			case PhysicalType::INT16:  i16 = arena.EnsureInt16Slot(out.slot); break;
			case PhysicalType::INT32:  i32 = arena.EnsureInt32Slot(out.slot); break;
			case PhysicalType::UINT32: u32 = arena.EnsureUInt32Slot(out.slot); break;
			default:                   i64 = arena.EnsureInt64Slot(out.slot); break;
		}
	}

	inline void Write(uint16_t row, int64_t val) noexcept
	{
		if (u8) u8[row] = static_cast<uint8_t>(val);
		else if (i16) i16[row] = static_cast<int16_t>(val);
		else if (i32) i32[row] = static_cast<int32_t>(val);
		else if (u32) u32[row] = static_cast<uint32_t>(val);
		else i64[row] = val;
	}
};

inline int64_t
NarrowOrConvertInt(int64_t v, LogicalTypeId src_id, LogicalTypeId dst_id)
{
	const int64_t logical_v = (src_id == LogicalTypeId::UINTEGER)
		? static_cast<int64_t>(static_cast<uint32_t>(v))
		: v;

	switch (dst_id)
	{
		case LogicalTypeId::BOOLEAN:
			return logical_v != 0 ? 1 : 0;
		case LogicalTypeId::TINYINT:
			if (logical_v < std::numeric_limits<int8_t>::min() ||
				logical_v > std::numeric_limits<int8_t>::max())
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "tinyint out of range");
			return static_cast<int64_t>(static_cast<uint8_t>(static_cast<int8_t>(logical_v)));
		case LogicalTypeId::SMALLINT:
			if (logical_v < std::numeric_limits<int16_t>::min() ||
				logical_v > std::numeric_limits<int16_t>::max())
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range");
			return static_cast<int16_t>(logical_v);
		case LogicalTypeId::INTEGER:
			if (src_id == LogicalTypeId::UINTEGER)
				return static_cast<int32_t>(static_cast<uint32_t>(logical_v));
			if (logical_v < std::numeric_limits<int32_t>::min() ||
				logical_v > std::numeric_limits<int32_t>::max())
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
			return static_cast<int32_t>(logical_v);
		case LogicalTypeId::UINTEGER:
			return static_cast<int64_t>(static_cast<uint32_t>(logical_v));
		case LogicalTypeId::BIGINT:
		default:
			return logical_v;
	}
}

inline NumericWideInt
RoundHalfAwayDivWide(NumericWideInt v, int scale_diff)
{
	if (scale_diff <= 0)
		return v;
	if (scale_diff > 38)
		return WideIntFromInt64(0);
	const NumericWideInt div = Pow10WideInt(scale_diff);
	const bool neg = v < 0;
	unsigned __int128 mag = neg
		? static_cast<unsigned __int128>(-(v + static_cast<NumericWideInt>(1))) + 1u
		: static_cast<unsigned __int128>(v);
	const unsigned __int128 udiv = static_cast<unsigned __int128>(div);
	const unsigned __int128 q = (mag + (udiv >> 1)) / udiv;
	if (neg)
		return -static_cast<NumericWideInt>(q);
	return static_cast<NumericWideInt>(q);
}

/* A finite number that may take none of the 128-bit bank's special codes
 * (see DecimalFitsBank128): beyond the bank it is out of range. */
inline void
CheckDecimalFitsBank128(NumericWideInt v)
{
	if (YAAP_UNLIKELY(!DecimalFitsBank128(v)))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
							"numeric value out of range for 128-bit decimal");
}

/* Enforce explicit declared NUMERIC(p, s) precision when attached via typmod.
 * PostgreSQL (apply_typmod_special) permits NaN in NUMERIC(p, s) but rejects
 * +/-Infinity with "numeric field overflow". */
inline void
CheckDecimalTypmodPrecision(NumericWideInt w, bool check_prec, NumericWideInt prec_limit)
{
	if (YAAP_UNLIKELY(check_prec &&
					  (IsDecimalInfinity(w) ||
					   (!IsDecimalNaN(w) && (w >= prec_limit || w <= -prec_limit)))))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric field overflow");
}

inline NumericWideInt
RescaleWideChecked(NumericWideInt v, int8_t from_scale, int8_t to_scale)
{
	/* -Infinity / Infinity / NaN are the same value at every scale. */
	if (from_scale == to_scale || IsDecimalSpecial(v))
		return v;
	if (to_scale < from_scale)
		return RoundHalfAwayDivWide(v, from_scale - to_scale);
	const int delta = to_scale - from_scale;
	if (delta > 38)
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric scale overflow");
	const NumericWideInt factor = Pow10WideInt(delta);
	NumericWideInt res = 0;
	if (WideIntMulOverflow(v, factor, &res))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow");
	CheckDecimalFitsBank128(res);
	return res;
}

inline void
WriteDecResultChecked(EvalBatchArena &arena,
					  const StepOperand &out,
					  NumericWideInt w,
					  bool is_const)
{
	if (is_const)
	{
		if (out.BankType() == PhysicalType::INT128)
			arena.SetInt128Constant(out.slot, w, false);
		else if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
			arena.SetInt64Constant(out.slot, DecimalNarrowTo64(w), false);
		else
		{
			if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow for 64-bit decimal");
			arena.SetInt64Constant(out.slot, static_cast<int64_t>(WideIntLow64(w)), false);
		}
	}
}

inline const char *
IntTargetTypeName(LogicalTypeId id) noexcept
{
	if (id == LogicalTypeId::SMALLINT)
		return "smallint";
	if (id == LogicalTypeId::BIGINT)
		return "bigint";
	if (id == LogicalTypeId::TINYINT)
		return "tinyint";
	if (id == LogicalTypeId::UINTEGER)
		return "oid";
	return "integer";
}

inline const char *
IntTargetTypeName(const LogicalType &t) noexcept
{
	return IntTargetTypeName(t.id);
}

void RegisterCastIntKernels(FunctionRegistry &reg);
void RegisterCastFloatKernels(FunctionRegistry &reg);
void RegisterCastDecimalKernels(FunctionRegistry &reg);

}  // namespace yaap::core::kernels::detail
