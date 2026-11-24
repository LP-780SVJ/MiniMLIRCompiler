#include "NPU/NPUOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"

using namespace mlir;
using namespace mlir::npu;

LogicalResult MatMulOp::verify() {
  auto lhs = getLhs().getType();
  auto rhs = getRhs().getType();
  auto res = getResult().getType();
  if (lhs.getRank() != 2 || rhs.getRank() != 2 || res.getRank() != 2)
    return emitOpError("requires rank-2 tensors");
  if (lhs.getElementType() != rhs.getElementType())
    return emitOpError("lhs and rhs element types must match");
  int64_t m = lhs.getDimSize(0), k = lhs.getDimSize(1), n = rhs.getDimSize(1);
  if (rhs.getDimSize(0) != k || res.getDimSize(0) != m ||
      res.getDimSize(1) != n)
    return emitOpError("matmul shape mismatch");
  if (Value bias = getBias()) {
    auto bTy = cast<RankedTensorType>(bias.getType());
    if (bTy.getRank() != 1 || bTy.getDimSize(0) != n)
      return emitOpError("bias must be 1D tensor of size ") << n;
  }
  return success();
}

LogicalResult AddOp::verify() {
  auto lhs = getLhs().getType();
  auto rhs = getRhs().getType();
  auto res = getResult().getType();
  if (lhs.getShape() != res.getShape())
    return emitOpError("lhs and result shapes must match");
  if (rhs.getShape() == lhs.getShape())
    return success();
  if (lhs.getRank() == 2 && rhs.getRank() == 1 &&
      rhs.getDimSize(0) == lhs.getDimSize(1))
    return success();
  return emitOpError("rhs must match lhs shape or be 1D bias");
}

LogicalResult ReluOp::verify() {
  if (getInput().getType() != getResult().getType())
    return emitOpError("input and result types must match");
  return success();
}

#define GET_OP_CLASSES
#include "NPU/NPUOps.cpp.inc"
