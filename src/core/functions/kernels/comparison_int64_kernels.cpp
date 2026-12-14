#include "functions/kernels/comparison_common.hpp"

namespace yaap::core::kernels::detail {

void CmpI64KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	IntCmpKernelFnImpl<int64_t, PhysicalType::INT64>(ctx, batch, step, program);
}

}  // namespace yaap::core::kernels::detail
