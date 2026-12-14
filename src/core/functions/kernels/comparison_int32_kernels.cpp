#include "functions/kernels/comparison_common.hpp"

namespace yaap::core::kernels::detail {

void CmpI32KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	IntCmpKernelFnImpl<int32_t, PhysicalType::INT32>(ctx, batch, step, program);
}

void CmpU32KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	IntCmpKernelFnImpl<uint32_t, PhysicalType::UINT32>(ctx, batch, step, program);
}

}  // namespace yaap::core::kernels::detail
