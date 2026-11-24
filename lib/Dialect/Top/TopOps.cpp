#include "Top/TopOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"

using namespace mlir;
using namespace mlir::top;

static LogicalResult verifyMatMulShapes(Operation *op, RankedTensorType lhs,
                                        RankedTensorType rhs,
                                        RankedTensorType res,
                                        Value bias = nullptr) {
  if (lhs.getRank() != 2 || rhs.getRank() != 2 || res.getRank() != 2)
    return op->emitOpError("requires rank-2 tensors");
  int64_t m = lhs.getDimSize(0), k = lhs.getDimSize(1), n = rhs.getDimSize(1);
  if (rhs.getDimSize(0) != k || res.getDimSize(0) != m ||
      res.getDimSize(1) != n)
    return op->emitOpError("matmul shape mismatch: [")
           << m << "," << k << "] x [" << rhs.getDimSize(0) << "," << n
           << "] -> [" << res.getDimSize(0) << "," << res.getDimSize(1) << "]";
  if (bias) {
    auto biasTy = cast<RankedTensorType>(bias.getType());
    if (biasTy.getRank() != 1 || biasTy.getDimSize(0) != n)
      return op->emitOpError("bias must be 1D tensor of size ") << n;
  }
  return success();
}

static LogicalResult verifyAddShapes(Operation *op, RankedTensorType lhs,
                                     RankedTensorType rhs,
                                     RankedTensorType res) {
  if (lhs != res)
    return op->emitOpError("lhs and result types must match");
  if (rhs == lhs)
    return success();
  if (lhs.getRank() == 2 && rhs.getRank() == 1 &&
      rhs.getDimSize(0) == lhs.getDimSize(1))
    return success();
  return op->emitOpError("rhs must match lhs shape or be 1D bias matching cols");
}

LogicalResult MatMulOp::verify() {
  return verifyMatMulShapes(*this, getLhs().getType(), getRhs().getType(),
                            getResult().getType());
}

LogicalResult FusedMatMulOp::verify() {
  return verifyMatMulShapes(*this, getLhs().getType(), getRhs().getType(),
                            getResult().getType(), getBias());
}

LogicalResult AddOp::verify() {
  return verifyAddShapes(*this, getLhs().getType(), getRhs().getType(),
                         getResult().getType());
}

LogicalResult FusedAddReluOp::verify() {
  return verifyAddShapes(*this, getLhs().getType(), getRhs().getType(),
                         getResult().getType());
}

LogicalResult ReluOp::verify() {
  if (getInput().getType() != getResult().getType())
    return emitOpError("input and result types must match");
  return success();
}

#define GET_OP_CLASSES
#include "Top/TopOps.cpp.inc"
