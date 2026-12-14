#include "functions/kernels/comparison_common.hpp"

namespace yaap::core::kernels::detail {

void CmpF32KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	FloatCmpKernelFnImpl<float, FloatIsNanBits, CompareFloatPg>(ctx, batch, step, program);
}

void CmpF64KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	FloatCmpKernelFnImpl<double, DoubleIsNanBits, CompareDoublePg>(ctx, batch, step, program);
}

}  // namespace yaap::core::kernels::detail
