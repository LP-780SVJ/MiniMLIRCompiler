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
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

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

// Quantize a static inline FP32 weight constant to symmetric INT8.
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

// Quantize an external FP32 WeightOp into an external INT8 binary buffer.
static std::pair<Value, float> quantizeExternalWeight(WeightOp wOp,
                                                      StringRef rawBuf,
                                                      std::string &outBin,
                                                      OpBuilder &builder) {
  int64_t off = wOp.getFileOffset();
  int64_t sz = wOp.getSizeBytes();
  int64_t numElems = sz / 4;
  const char *src = rawBuf.data() + off;

  float maxAbs = 0.0f;
  for (int64_t i = 0; i < numElems; ++i) {
    float v;
    std::memcpy(&v, src + i * 4, 4);
    maxAbs = std::max(maxAbs, std::fabs(v));
  }
  float scale = std::max(maxAbs / 127.0f, 1e-8f);

  int64_t newOff = static_cast<int64_t>(outBin.size());
  outBin.reserve(outBin.size() + static_cast<size_t>(numElems));
  for (int64_t i = 0; i < numElems; ++i) {
    float v;
    std::memcpy(&v, src + i * 4, 4);
    float q = std::clamp(std::round(v / scale), -127.0f, 127.0f);
    outBin.push_back(static_cast<char>(static_cast<int8_t>(q)));
  }

  auto i8Ty = toI8Tensor(wOp.getType());
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(wOp);
  auto qW = WeightOp::create(builder, wOp.getLoc(), i8Ty, newOff, numElems);
  if (auto name = wOp->getAttr("onnx.name"))
    qW->setAttr("onnx.name", name);
  return {qW.getResult(), scale};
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
  Option<std::string> qweights{
      *this, "qweights",
      llvm::cl::desc("Optional output binary path for quantized external weights")};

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

    // Load external FP32 weights file if present.
    std::unique_ptr<llvm::MemoryBuffer> extWeightsBuf;
    StringRef extRaw;
    std::string extOutBin;
    bool hasExternalWeights = false;
    if (auto wfAttr = func->getAttrOfType<StringAttr>("npu.weights_file")) {
      auto bufOrErr = llvm::MemoryBuffer::getFile(wfAttr.getValue());
      if (!bufOrErr) {
        func.emitError() << "cannot read external weights file: "
                         << wfAttr.getValue();
        signalPassFailure();
        return;
      }
      extWeightsBuf = std::move(*bufOrErr);
      extRaw = extWeightsBuf->getBuffer();
      hasExternalWeights = true;
    }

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
    SmallVector<WeightOp> remainingFp32Weights;

    auto quantizeWeightOperand = [&](Value wVal) -> std::pair<Value, float> {
      if (auto cst = wVal.getDefiningOp<arith::ConstantOp>()) {
        auto res = quantizeWeightConst(cst, builder);
        toErase.push_back(cst);
        return res;
      }
      if (auto wOp = wVal.getDefiningOp<WeightOp>()) {
        auto res = quantizeExternalWeight(wOp, extRaw, extOutBin, builder);
        toErase.push_back(wOp);
        return res;
      }
      if (qValue.count(wVal))
        return {qValue[wVal], qScale[wVal]};
      return {Value(), 1.0f};
    };

    for (Operation *op : ops) {
      if (auto mm = dyn_cast<MatMulOp>(op)) {
        if (!qValue.count(mm.getLhs()))
          continue;
        Value qLhs = qValue[mm.getLhs()];
        float sLhs = qScale[mm.getLhs()];
        auto [qRhs, sRhs] = quantizeWeightOperand(mm.getRhs());
        if (!qRhs)
          continue;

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
      } else if (auto conv = dyn_cast<Conv2DOp>(op)) {
        if (!qValue.count(conv.getInput()))
          continue;
        Value qIn = qValue[conv.getInput()];
        float sIn = qScale[conv.getInput()];
        auto [qW, sW] = quantizeWeightOperand(conv.getWeight());
        if (!qW)
          continue;

        float sOut = lookupScale(conv);
        builder.setInsertionPoint(conv);
        auto qConv = Conv2DOp::create(
            builder, conv.getLoc(), toI8Tensor(conv.getType()), qIn, qW,
            conv.getBias(), conv.getStrideHAttr(), conv.getStrideWAttr(),
            conv.getPadHAttr(), conv.getPadWAttr(), conv.getHasReluAttr(),
            builder.getF32FloatAttr(sIn), builder.getF32FloatAttr(sW),
            builder.getF32FloatAttr(sOut), conv.getTileHAttr(),
            conv.getTileWAttr(), conv.getTileCoAttr(), conv.getTileCiAttr(),
            conv.getReuseModeAttr());
        if (auto name = conv->getAttr("onnx.name"))
          qConv->setAttr("onnx.name", name);
        qValue[conv.getResult()] = qConv.getResult();
        qScale[conv.getResult()] = sOut;
        toErase.push_back(conv);
      } else if (auto pool = dyn_cast<MaxPool2DOp>(op)) {
        if (!qValue.count(pool.getInput()))
          continue;
        Value qIn = qValue[pool.getInput()];
        float sIn = qScale[pool.getInput()];
        builder.setInsertionPoint(pool);
        auto qPool = MaxPool2DOp::create(
            builder, pool.getLoc(), toI8Tensor(pool.getType()), qIn,
            pool.getKernelHAttr(), pool.getKernelWAttr(), pool.getStrideHAttr(),
            pool.getStrideWAttr(), pool.getPadHAttr(), pool.getPadWAttr(),
            pool.getTileHAttr(), pool.getTileWAttr(), pool.getTileCAttr());
        if (auto name = pool->getAttr("onnx.name"))
          qPool->setAttr("onnx.name", name);
        qValue[pool.getResult()] = qPool.getResult();
        qScale[pool.getResult()] = sIn; // MaxPool preserves symmetric scale.
        toErase.push_back(pool);
      } else if (auto add = dyn_cast<AddOp>(op)) {
        if (!qValue.count(add.getLhs()))
          continue;
        Value qLhs = qValue[add.getLhs()];
        float sLhs = qScale[add.getLhs()];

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

    for (auto it = toErase.rbegin(); it != toErase.rend(); ++it) {
      if ((*it)->use_empty())
        (*it)->erase();
    }

    // If external weights were quantized, also copy any remaining FP32 biases
    // stored as external WeightOps into the new combined binary and update path.
    if (hasExternalWeights && !extOutBin.empty()) {
      for (Operation &op : block) {
        if (auto wOp = dyn_cast<WeightOp>(&op)) {
          if (cast<RankedTensorType>(wOp.getType()).getElementType().isF32()) {
            int64_t oldOff = wOp.getFileOffset();
            int64_t sz = wOp.getSizeBytes();
            int64_t newOff = static_cast<int64_t>(extOutBin.size());
            extOutBin.append(extRaw.data() + oldOff, static_cast<size_t>(sz));
            wOp.setFileOffsetAttr(builder.getI64IntegerAttr(newOff));
          }
        }
      }

      std::string outPath = qweights.getValue();
      if (outPath.empty()) {
        SmallString<256> p(
            func->getAttrOfType<StringAttr>("npu.weights_file").getValue());
        llvm::sys::path::remove_filename(p);
        llvm::sys::path::append(p, "weights_i8.bin");
        outPath = std::string(p.str());
      }
      std::error_code ec;
      llvm::raw_fd_ostream os(outPath, ec, llvm::sys::fs::OF_None);
      if (ec) {
        func.emitError() << "cannot write quantized weights " << outPath << ": "
                         << ec.message();
        signalPassFailure();
        return;
      }
      os << extOutBin;
      func->setAttr("npu.weights_file", builder.getStringAttr(outPath));
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::npu::createNPUQuantizePass(std::string calibPath) {
  return std::make_unique<NPUQuantizePass>(std::move(calibPath));
}
