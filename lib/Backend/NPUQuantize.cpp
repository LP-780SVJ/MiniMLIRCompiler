#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "NPU/NPUPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

using namespace mlir;
using namespace mlir::npu;

namespace {

llvm::Expected<llvm::StringMap<float>> loadCalibScales(StringRef path) {
  llvm::StringMap<float> scales;
  if (path.empty())
    return scales;
  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf)
    return llvm::createStringError(buf.getError(), "cannot read calib file %s",
                                   path.str().c_str());
  auto parsed = llvm::json::parse((*buf)->getBuffer());
  if (!parsed)
    return parsed.takeError();
  auto *root = parsed->getAsObject();
  if (!root)
    return llvm::createStringError("calibration JSON must be an object");
  const auto *table = root->getObject("scales");
  if (!table)
    table = root;
  for (const auto &kv : *table) {
    if (auto val = kv.second.getAsNumber())
      scales[kv.first] = std::max(static_cast<float>(*val), 1e-8f);
  }
  return scales;
}

static RankedTensorType toI8Tensor(Type ty) {
  auto rty = cast<RankedTensorType>(ty);
  return RankedTensorType::get(rty.getShape(),
                               IntegerType::get(rty.getContext(), 8));
}

// Quantize a static FP32 weight constant to symmetric INT8, returning (newVal, scale).
static std::pair<Value, float> quantizeWeightConst(arith::ConstantOp cst,
                                                   OpBuilder &builder) {
  auto dense = cast<DenseFPElementsAttr>(cst.getValue());
  float maxAbs = 0.0f;
  for (const APFloat &v : dense.getValues<APFloat>())
    maxAbs = std::max(maxAbs, std::fabs(v.convertToFloat()));
  float scale = std::max(maxAbs / 127.0f, 1e-8f);

  SmallVector<int8_t> qvals;
  qvals.reserve(dense.getNumElements());
  for (const APFloat &v : dense.getValues<APFloat>()) {
    float q = std::round(v.convertToFloat() / scale);
    q = std::clamp(q, -127.0f, 127.0f);
    qvals.push_back(static_cast<int8_t>(q));
  }

  auto i8Ty = toI8Tensor(cst.getType());
  auto attr = DenseElementsAttr::get(i8Ty, llvm::ArrayRef<int8_t>(qvals));
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(cst);
  auto qCst = arith::ConstantOp::create(builder, cst.getLoc(), i8Ty, attr);
  if (auto name = cst->getAttr("onnx.name"))
    qCst->setAttr("onnx.name", name);
  return {qCst.getResult(), scale};
}

struct NPUQuantizePass final
    : PassWrapper<NPUQuantizePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NPUQuantizePass)

  NPUQuantizePass() = default;
  explicit NPUQuantizePass(std::string path) { calib = std::move(path); }
  NPUQuantizePass(const NPUQuantizePass &other) : PassWrapper(other) {}

  StringRef getArgument() const override { return "npu-quantize"; }
  StringRef getDescription() const override {
    return "Symmetric INT8 post-training quantization (TPU-MLIR style)";
  }

  Option<std::string> calib{*this, "calib",
                            llvm::cl::desc("Path to calibration scales JSON")};

  void runOnOperation() override {
    auto scalesOrErr = loadCalibScales(calib.getValue());
    if (!scalesOrErr) {
      getOperation().emitError() << llvm::toString(scalesOrErr.takeError());
      signalPassFailure();
      return;
    }
    const auto &calibScales = *scalesOrErr;
    func::FuncOp func = getOperation();
    Block &block = func.front();
    OpBuilder builder(&getContext());

    llvm::DenseMap<Value, Value> qValue;
    llvm::DenseMap<Value, float> qScale;

    auto lookupScale = [&](Operation *op, StringRef fallback = "") -> float {
      if (op) {
        if (auto name = op->getAttrOfType<StringAttr>("onnx.name")) {
          auto it = calibScales.find(name.getValue());
          if (it != calibScales.end())
            return it->second;
        }
      }
      if (!fallback.empty()) {
        auto it = calibScales.find(fallback);
        if (it != calibScales.end())
          return it->second;
      }
      return 1.0f / 127.0f;
    };

    // 1. Insert npu.quantize for every FP32 function input.
    builder.setInsertionPointToStart(&block);
    for (unsigned i = 0; i < block.getNumArguments(); ++i) {
      BlockArgument arg = block.getArgument(i);
      auto rty = dyn_cast<RankedTensorType>(arg.getType());
      if (!rty || !rty.getElementType().isF32())
        continue;
      StringRef name = "";
      if (auto attr = func.getArgAttrOfType<StringAttr>(i, "onnx.name"))
        name = attr.getValue();
      float scale = lookupScale(nullptr, name);
      auto qOp = QuantizeOp::create(builder, func.getLoc(), toI8Tensor(rty),
                                    arg, builder.getF32FloatAttr(scale),
                                    builder.getI64IntegerAttr(0),
                                    builder.getI64IntegerAttr(0));
      qValue[arg] = qOp.getResult();
      qScale[arg] = scale;
    }

    // 2. Quantize NPU compute ops in program order.
    SmallVector<Operation *> ops;
    for (Operation &op : block)
      ops.push_back(&op);

    SmallVector<Operation *> toErase;
    for (Operation *op : ops) {
      if (auto mm = dyn_cast<MatMulOp>(op)) {
        if (!qValue.count(mm.getLhs()))
          continue;
        Value qLhs = qValue[mm.getLhs()];
        float sLhs = qScale[mm.getLhs()];

        Value qRhs;
        float sRhs = 1.0f;
        if (auto cst = mm.getRhs().getDefiningOp<arith::ConstantOp>()) {
          std::tie(qRhs, sRhs) = quantizeWeightConst(cst, builder);
          toErase.push_back(cst);
        } else if (qValue.count(mm.getRhs())) {
          qRhs = qValue[mm.getRhs()];
          sRhs = qScale[mm.getRhs()];
        } else {
          continue;
        }

        float sOut = lookupScale(mm);
        builder.setInsertionPoint(mm);
        auto qMM = MatMulOp::create(
            builder, mm.getLoc(), toI8Tensor(mm.getType()), qLhs, qRhs,
            mm.getBias(), mm.getHasReluAttr(), builder.getF32FloatAttr(sLhs),
            builder.getF32FloatAttr(sRhs), builder.getF32FloatAttr(sOut),
            mm.getTileMAttr(), mm.getTileNAttr(), mm.getTileKAttr(),
            mm.getReuseModeAttr());
        if (auto name = mm->getAttr("onnx.name"))
          qMM->setAttr("onnx.name", name);
        qValue[mm.getResult()] = qMM.getResult();
        qScale[mm.getResult()] = sOut;
        toErase.push_back(mm);
      } else if (auto add = dyn_cast<AddOp>(op)) {
        if (!qValue.count(add.getLhs()))
          continue;
        Value qLhs = qValue[add.getLhs()];
        float sLhs = qScale[add.getLhs()];

        // 1D bias stays FP32; 2D residual operand uses its quantized INT8 value.
        Value qRhs = add.getRhs();
        float sRhs = 1.0f;
        if (qValue.count(add.getRhs())) {
          qRhs = qValue[add.getRhs()];
          sRhs = qScale[add.getRhs()];
        }

        float sOut = lookupScale(add);
        builder.setInsertionPoint(add);
        auto qAdd = AddOp::create(
            builder, add.getLoc(), toI8Tensor(add.getType()), qLhs, qRhs,
            add.getHasReluAttr(), builder.getF32FloatAttr(sLhs),
            builder.getF32FloatAttr(sRhs), builder.getF32FloatAttr(sOut),
            add.getTileMAttr(), add.getTileNAttr());
        if (auto name = add->getAttr("onnx.name"))
          qAdd->setAttr("onnx.name", name);
        qValue[add.getResult()] = qAdd.getResult();
        qScale[add.getResult()] = sOut;
        toErase.push_back(add);
      } else if (auto relu = dyn_cast<ReluOp>(op)) {
        if (!qValue.count(relu.getInput()))
          continue;
        Value qIn = qValue[relu.getInput()];
        float sIn = qScale[relu.getInput()];
        builder.setInsertionPoint(relu);
        auto qRelu = ReluOp::create(builder, relu.getLoc(),
                                    toI8Tensor(relu.getType()), qIn,
                                    relu.getTileMAttr(), relu.getTileNAttr());
        if (auto name = relu->getAttr("onnx.name"))
          qRelu->setAttr("onnx.name", name);
        qValue[relu.getResult()] = qRelu.getResult();
        qScale[relu.getResult()] = sIn;
        toErase.push_back(relu);
      } else if (auto ret = dyn_cast<func::ReturnOp>(op)) {
        builder.setInsertionPoint(ret);
        for (unsigned i = 0; i < ret.getNumOperands(); ++i) {
          Value v = ret.getOperand(i);
          if (!qValue.count(v))
            continue;
          auto dq = DequantizeOp::create(
              builder, ret.getLoc(), v.getType(), qValue[v],
              builder.getF32FloatAttr(qScale[v]), builder.getI64IntegerAttr(0),
              builder.getI64IntegerAttr(0));
          if (Operation *def = v.getDefiningOp()) {
            if (auto name = def->getAttr("onnx.name"))
              dq->setAttr("onnx.name", name);
          }
          ret.setOperand(i, dq.getResult());
        }
      }
    }

    // Erase replaced FP32 ops in reverse order so uses are gone first.
    for (auto it = toErase.rbegin(); it != toErase.rend(); ++it) {
      if ((*it)->use_empty())
        (*it)->erase();
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::npu::createNPUQuantizePass(std::string calibPath) {
  return std::make_unique<NPUQuantizePass>(std::move(calibPath));
}
