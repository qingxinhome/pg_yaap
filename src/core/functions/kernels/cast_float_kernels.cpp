#include "functions/kernels/cast_common.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

namespace yaap::core::kernels {

using namespace detail;

namespace {

template <bool SrcIsU32, bool SrcTinyint, typename OutFloat>
struct CastIntToFloatOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline OutFloat Apply(In v) noexcept
	{
		if constexpr (SrcTinyint)
			return static_cast<OutFloat>(static_cast<int8_t>(v));
		else if constexpr (SrcIsU32)
			return static_cast<OutFloat>(static_cast<uint32_t>(v));
		else
			return static_cast<OutFloat>(v);
	}
};

template <typename OutFloat>
inline void
CastIntToFloatOutDispatch(EvalCtx &ctx, EvalBatch &batch, const StepOperand &in_op, const StepOperand &out_op)
{
	switch (in_op.BankType())
	{
		case PhysicalType::INT8:
			if (in_op.type.id == LogicalTypeId::TINYINT)
				UnaryExecute<CastIntToFloatOp<false, true, OutFloat>, uint8_t, OutFloat>(ctx, batch, in_op, out_op);
			else
				UnaryExecute<CastIntToFloatOp<false, false, OutFloat>, uint8_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT16:
			UnaryExecute<CastIntToFloatOp<false, false, OutFloat>, int16_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT32:
			UnaryExecute<CastIntToFloatOp<false, false, OutFloat>, int32_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::UINT32:
			UnaryExecute<CastIntToFloatOp<true, false, OutFloat>, uint32_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT64:
		default:
			if (in_op.type.id == LogicalTypeId::UINTEGER)
				UnaryExecute<CastIntToFloatOp<true, false, OutFloat>, int64_t, OutFloat>(ctx, batch, in_op, out_op);
			else
				UnaryExecute<CastIntToFloatOp<false, false, OutFloat>, int64_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
	}
}

void
CastIntToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (step.out.BankType() == PhysicalType::FLOAT32)
		CastIntToFloatOutDispatch<float>(ctx, batch, in_op, step.out);
	else
		CastIntToFloatOutDispatch<double>(ctx, batch, in_op, step.out);
}

template <LogicalTypeId DstId, typename OutInt>
struct CastFloatToIntOp {
	template <typename InFloat>
	static inline bool WillOverflow(InFloat d) noexcept
	{
		if constexpr (std::is_same_v<InFloat, float>)
		{
			if (Float32IsNonFiniteBits(d))
				return true;
		}
		else
		{
			if (DoubleIsNonFiniteBits(d))
				return true;
		}
		const double r = std::nearbyint(static_cast<double>(d));
		if (r >= 9223372036854775808.0 || r < -9223372036854775808.0)
			return true;
		const int64_t iv = static_cast<int64_t>(r);
		if constexpr (DstId == LogicalTypeId::TINYINT)
			return iv < std::numeric_limits<int8_t>::min() || iv > std::numeric_limits<int8_t>::max();
		else if constexpr (DstId == LogicalTypeId::SMALLINT)
			return iv < std::numeric_limits<int16_t>::min() || iv > std::numeric_limits<int16_t>::max();
		else if constexpr (DstId == LogicalTypeId::INTEGER)
			return iv < std::numeric_limits<int32_t>::min() || iv > std::numeric_limits<int32_t>::max();
		else if constexpr (DstId == LogicalTypeId::UINTEGER)
			return iv < 0 || iv > std::numeric_limits<uint32_t>::max();
		else
			return false;
	}
	template <typename InFloat>
	static inline OutInt ApplyUnchecked(InFloat d) noexcept
	{
		const int64_t iv = static_cast<int64_t>(std::nearbyint(static_cast<double>(d)));
		if constexpr (DstId == LogicalTypeId::BOOLEAN)
			return static_cast<OutInt>(iv != 0 ? 1 : 0);
		else if constexpr (DstId == LogicalTypeId::TINYINT)
			return static_cast<OutInt>(static_cast<uint8_t>(static_cast<int8_t>(iv)));
		else
			return static_cast<OutInt>(iv);
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
	}
};

template <typename InFloat, typename OutInt>
inline void
DispatchCastFloatToIntOut(EvalCtx &ctx, EvalBatch &batch, const StepOperand &in_op, const StepOperand &out_op)
{
	switch (out_op.type.id)
	{
		case LogicalTypeId::BOOLEAN:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::BOOLEAN, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::TINYINT:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::TINYINT, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::SMALLINT: UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::SMALLINT, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::INTEGER:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::INTEGER, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::UINTEGER: UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::UINTEGER, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::BIGINT:
		default:                      UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::BIGINT, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
	}
}

template <typename InFloat>
inline void
DispatchCastFloatToIntIn(EvalCtx &ctx, EvalBatch &batch, const StepOperand &in_op, const StepOperand &out_op)
{
	switch (out_op.BankType())
	{
		case PhysicalType::INT8:   DispatchCastFloatToIntOut<InFloat, uint8_t>(ctx, batch, in_op, out_op); break;
		case PhysicalType::INT16:  DispatchCastFloatToIntOut<InFloat, int16_t>(ctx, batch, in_op, out_op); break;
		case PhysicalType::INT32:  DispatchCastFloatToIntOut<InFloat, int32_t>(ctx, batch, in_op, out_op); break;
		case PhysicalType::UINT32: DispatchCastFloatToIntOut<InFloat, uint32_t>(ctx, batch, in_op, out_op); break;
		default:                   DispatchCastFloatToIntOut<InFloat, int64_t>(ctx, batch, in_op, out_op); break;
	}
}

void
CastFloatToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.BankType() == PhysicalType::FLOAT32)
		DispatchCastFloatToIntIn<float>(ctx, batch, in_op, step.out);
	else
		DispatchCastFloatToIntIn<double>(ctx, batch, in_op, step.out);
}

struct IdentityFloat32Op {
	static constexpr bool kCanThrow = false;
	static inline float Apply(float f) noexcept { return f; }
};

struct IdentityDoubleOp {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double d) noexcept { return d; }
};

struct Float32ToDoubleOp {
	static constexpr bool kCanThrow = false;
	static inline double Apply(float f) noexcept { return static_cast<double>(f); }
};

struct CastDoubleToRealOp {
	static inline bool WillOverflow(double d) noexcept
	{
		if (DoubleIsNonFiniteBits(d))
			return false;
		const float f = static_cast<float>(d);
		return Float32IsNonFiniteBits(f) || (f == 0.0f && d != 0.0);
	}
	static inline float ApplyUnchecked(double d) noexcept
	{
		return static_cast<float>(d);
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range for type real");
	}
};

void
CastFloatToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_f32 = (in_op.BankType() == PhysicalType::FLOAT32);
	const bool out_f32 = (step.out.BankType() == PhysicalType::FLOAT32);
	if (in_f32 && out_f32)
		UnaryExecute<IdentityFloat32Op, float, float>(ctx, batch, in_op, step.out);
	else if (in_f32 && !out_f32)
		UnaryExecute<Float32ToDoubleOp, float, double>(ctx, batch, in_op, step.out);
	else if (!in_f32 && out_f32)
		UnaryExecuteChecked<CastDoubleToRealOp, double, float>(ctx, batch, in_op, step.out);
	else
		UnaryExecute<IdentityDoubleOp, double, double>(ctx, batch, in_op, step.out);
}

}  // namespace

namespace detail {

void
RegisterCastFloatKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kPureNoThrow{
		true, true, false, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kCastIntToFloat, "cast.int_to_float", CastIntToFloatFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToInt, "cast.float_to_int", CastFloatToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToFloat, "cast.float_to_float", CastFloatToFloatFn, kPureThrow);
}

}  // namespace detail

}  // namespace yaap::core::kernels
