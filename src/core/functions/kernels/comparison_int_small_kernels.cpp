#include "functions/kernels/comparison_common.hpp"

namespace yaap::core::kernels::detail {

void CmpU8KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	IntCmpKernelFnImpl<uint8_t, PhysicalType::INT8>(ctx, batch, step, program);
}

void CmpI16KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	IntCmpKernelFnImpl<int16_t, PhysicalType::INT16>(ctx, batch, step, program);
}

}  // namespace yaap::core::kernels::detail
