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

LogicalResult Conv2DOp::verify() {
  auto inTy = getInput().getType();
  auto wTy = getWeight().getType();
  auto outTy = getResult().getType();
  if (inTy.getRank() != 4 || wTy.getRank() != 4 || outTy.getRank() != 4)
    return emitOpError("requires rank-4 NCHW tensors");
  if (inTy.getElementType() != wTy.getElementType())
    return emitOpError("input and weight element types must match");
  int64_t n = inTy.getDimSize(0), ci = inTy.getDimSize(1),
          hi = inTy.getDimSize(2), wi = inTy.getDimSize(3);
  int64_t co = wTy.getDimSize(0), wci = wTy.getDimSize(1),
          kh = wTy.getDimSize(2), kw = wTy.getDimSize(3);
  int64_t sh = getStrideH(), sw = getStrideW(), ph = getPadH(), pw = getPadW();
  if (wci != ci || sh <= 0 || sw <= 0)
    return emitOpError("invalid conv2d channels or strides");
  int64_t expHo = (hi + 2 * ph - kh) / sh + 1;
  int64_t expWo = (wi + 2 * pw - kw) / sw + 1;
  if (outTy.getDimSize(0) != n || outTy.getDimSize(1) != co ||
      outTy.getDimSize(2) != expHo || outTy.getDimSize(3) != expWo)
    return emitOpError("conv2d output shape mismatch");
  if (Value b = getBias()) {
    auto bTy = cast<RankedTensorType>(b.getType());
    if (bTy.getRank() != 1 || bTy.getDimSize(0) != co)
      return emitOpError("conv2d bias must be 1D tensor of size ") << co;
  }
  return success();
}

LogicalResult MaxPool2DOp::verify() {
  auto inTy = getInput().getType();
  auto outTy = getResult().getType();
  if (inTy.getRank() != 4 || outTy.getRank() != 4)
    return emitOpError("requires rank-4 NCHW tensors");
  if (inTy.getElementType() != outTy.getElementType())
    return emitOpError("input and output element types must match");
  int64_t n = inTy.getDimSize(0), c = inTy.getDimSize(1),
          hi = inTy.getDimSize(2), wi = inTy.getDimSize(3);
  int64_t kh = getKernelH(), kw = getKernelW(), sh = getStrideH(),
          sw = getStrideW(), ph = getPadH(), pw = getPadW();
  int64_t expHo = (hi + 2 * ph - kh) / sh + 1;
  int64_t expWo = (wi + 2 * pw - kw) / sw + 1;
  if (outTy.getDimSize(0) != n || outTy.getDimSize(1) != c ||
      outTy.getDimSize(2) != expHo || outTy.getDimSize(3) != expWo)
    return emitOpError("maxpool2d output shape mismatch");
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
