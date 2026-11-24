#include "NPU/HardwareConfig.h"
#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "NPU/NPUPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include <algorithm>
#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::npu;

namespace {

struct DRAMTensor {
  int64_t id;
  std::string name;
  std::string kind; // "input" | "constant" | "intermediate" | "output"
  int64_t rows;
  int64_t cols;
  int64_t elemBytes;
  int64_t base;
  int64_t sizeBytes;
};

static int64_t elemBytesOf(RankedTensorType ty) {
  return ty.getElementType().isF32() ? 4 : 1;
}

static std::pair<int64_t, int64_t> rowsColsOf(RankedTensorType ty) {
  if (ty.getRank() == 1)
    return {1, ty.getDimSize(0)};
  return {ty.getDimSize(0), ty.getDimSize(1)};
}

struct NPULowerToCmdPass final
    : PassWrapper<NPULowerToCmdPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NPULowerToCmdPass)

  NPULowerToCmdPass() = default;
  NPULowerToCmdPass(std::string cfgPath, bool db) {
    config = std::move(cfgPath);
    doubleBuffer = db;
  }
  NPULowerToCmdPass(const NPULowerToCmdPass &other) : PassWrapper(other) {}

  StringRef getArgument() const override { return "npu-lower-to-cmd"; }
  StringRef getDescription() const override {
    return "Allocate DRAM/SRAM and lower NPU compute ops to Command IR";
  }

  Option<std::string> config{*this, "config",
                             llvm::cl::desc("Hardware target JSON")};
  Option<bool> doubleBuffer{
      *this, "double-buffer",
      llvm::cl::desc("Enable ping-pong SRAM double buffering & async DMA"),
      llvm::cl::init(false)};

  void runOnOperation() override {
    auto cfgOrErr = loadHardwareConfig(config.getValue());
    if (!cfgOrErr) {
      getOperation().emitError() << llvm::toString(cfgOrErr.takeError());
      signalPassFailure();
      return;
    }
    const HardwareConfig &cfg = *cfgOrErr;
    func::FuncOp func = getOperation();
    Block &block = func.front();
    OpBuilder builder(&getContext());

    // 1. Collect return values so we can mark output tensors.
    auto retOp = cast<func::ReturnOp>(block.getTerminator());
    llvm::DenseMap<Value, unsigned> outputIndex;
    for (unsigned i = 0; i < retOp.getNumOperands(); ++i)
      outputIndex[retOp.getOperand(i)] = i;

    // 2. Assign aligned DRAM addresses to all tensors in func.
    std::vector<DRAMTensor> dramTensors;
    llvm::DenseMap<Value, int64_t> tensorIdMap;
    int64_t nextDramOffset = 0;

    auto allocDRAM = [&](Value v, StringRef name, StringRef kind) -> int64_t {
      auto rty = cast<RankedTensorType>(v.getType());
      auto [rows, cols] = rowsColsOf(rty);
      int64_t eb = elemBytesOf(rty);
      int64_t size = rows * cols * eb;
      int64_t id = static_cast<int64_t>(dramTensors.size());
      dramTensors.push_back(
          {id, name.str(), kind.str(), rows, cols, eb, nextDramOffset, size});
      nextDramOffset += alignUp(size, cfg.alignmentBytes);
      tensorIdMap[v] = id;
      return id;
    };

    for (unsigned i = 0; i < block.getNumArguments(); ++i) {
      std::string name = "input_" + std::to_string(i);
      if (auto attr = func.getArgAttrOfType<StringAttr>(i, "onnx.name"))
        name = attr.getValue().str();
      allocDRAM(block.getArgument(i), name, "input");
    }

    SmallVector<Operation *> computeOps;
    for (Operation &op : block) {
      if (auto cst = dyn_cast<arith::ConstantOp>(&op)) {
        std::string name = "const_" + std::to_string(dramTensors.size());
        if (auto attr = cst->getAttrOfType<StringAttr>("onnx.name"))
          name = attr.getValue().str();
        int64_t tid = allocDRAM(cst.getResult(), name, "constant");
        cst->setAttr("npu.tensor_id", builder.getI64IntegerAttr(tid));
      } else if (isa<MatMulOp, AddOp, ReluOp, QuantizeOp, DequantizeOp>(&op)) {
        Value res = op.getResult(0);
        bool isOut = outputIndex.count(res) > 0;
        std::string name = "t_" + std::to_string(dramTensors.size());
        if (auto attr = op.getAttrOfType<StringAttr>("onnx.name"))
          name = attr.getValue().str();
        else if (isOut)
          name = "output_" + std::to_string(outputIndex[res]);
        allocDRAM(res, name, isOut ? "output" : "intermediate");
        computeOps.push_back(&op);
      }
    }

    int64_t sramPeak = 0;
    int64_t nextEventId = 0;

    // Helper: emit 2D tiled vector op (add / relu / quantize / dequantize).
    auto emitVecOp = [&](Operation *op, StringRef kind, Value aVal, Value bVal,
                         Value outVal, int64_t tm, int64_t tn, bool hasRelu,
                         float aScale, float bScale, float outScale) {
      const auto &aT = dramTensors[tensorIdMap[aVal]];
      const auto &outT = dramTensors[tensorIdMap[outVal]];
      bool hasB = (bVal != nullptr);
      const DRAMTensor *bT = hasB ? &dramTensors[tensorIdMap[bVal]] : nullptr;
      bool isBias1D = hasB && (bT->rows == 1 && outT.rows > 1);

      int64_t M = outT.rows, N = outT.cols;
      if (tm <= 0) tm = std::min<int64_t>(M, 32);
      if (tn <= 0) tn = std::min<int64_t>(N, 32);

      int64_t aBufSize = alignUp(tm * tn * aT.elemBytes, cfg.alignmentBytes);
      int64_t bBufSize =
          hasB ? alignUp((isBias1D ? 1 : tm) * tn * bT->elemBytes,
                         cfg.alignmentBytes)
               : 0;
      int64_t outBufSize = alignUp(tm * tn * outT.elemBytes, cfg.alignmentBytes);
      int64_t aSram = 0;
      int64_t bSram = hasB ? aBufSize : -1;
      int64_t outSram = aBufSize + bBufSize;
      sramPeak = std::max(sramPeak, outSram + outBufSize);

      builder.setInsertionPoint(op);
      Location loc = op->getLoc();
      for (int64_t m0 = 0; m0 < M; m0 += tm) {
        int64_t curM = std::min(tm, M - m0);
        for (int64_t n0 = 0; n0 < N; n0 += tn) {
          int64_t curN = std::min(tn, N - n0);
          int64_t aOff = aT.base + (m0 * aT.cols + n0) * aT.elemBytes;
          DMALoadOp::create(builder, loc, aT.id, aOff, aSram, curM, curN,
                            aT.cols * aT.elemBytes, aT.elemBytes, false, -1);
          if (hasB) {
            int64_t bRows = isBias1D ? 1 : curM;
            int64_t bOff =
                bT->base + ((isBias1D ? 0 : m0) * bT->cols + n0) * bT->elemBytes;
            DMALoadOp::create(builder, loc, bT->id, bOff, bSram, bRows, curN,
                              bT->cols * bT->elemBytes, bT->elemBytes, false, -1);
          }
          bool isInt8 = (aT.elemBytes == 1);
          VecOp::create(builder, loc, kind, aSram, bSram, outSram, curM, curN,
                        isBias1D, hasRelu, isInt8, llvm::APFloat(aScale),
                        llvm::APFloat(bScale), llvm::APFloat(outScale));
          int64_t outOff = outT.base + (m0 * outT.cols + n0) * outT.elemBytes;
          DMAStoreOp::create(builder, loc, outT.id, outOff, outSram, curM, curN,
                             outT.cols * outT.elemBytes, outT.elemBytes, false,
                             -1);
        }
      }
    };

    // 3. Lower each NPU compute op into concrete NPU command ops.
    for (Operation *op : computeOps) {
      if (auto mm = dyn_cast<MatMulOp>(op)) {
        const auto &aT = dramTensors[tensorIdMap[mm.getLhs()]];
        const auto &bT = dramTensors[tensorIdMap[mm.getRhs()]];
        const auto &cT = dramTensors[tensorIdMap[mm.getResult()]];
        bool hasBias = (mm.getBias() != nullptr);
        const DRAMTensor *biasT =
            hasBias ? &dramTensors[tensorIdMap[mm.getBias()]] : nullptr;

        int64_t M = aT.rows, K = aT.cols, N = bT.cols;
        int64_t tm = mm.getTileM() > 0 ? mm.getTileM() : std::min<int64_t>(M, 16);
        int64_t tn = mm.getTileN() > 0 ? mm.getTileN() : std::min<int64_t>(N, 16);
        int64_t tk = mm.getTileK() > 0 ? mm.getTileK() : std::min<int64_t>(K, 16);
        int64_t numN = (N + tn - 1) / tn;
        int64_t numK = (K + tk - 1) / tk;
        int64_t elemB = aT.elemBytes;
        bool isInt8 = (elemB == 1);
        bool outIsInt8 = (cT.elemBytes == 1);

        // SRAM layout: [C_acc (FP32/INT32)] [bias?] [A_region] [B_region]
        int64_t cSize = alignUp(tm * tn * 4, cfg.alignmentBytes);
        int64_t biasSize = hasBias ? alignUp(tn * 4, cfg.alignmentBytes) : 0;
        int64_t aSliceSize = alignUp(tm * tk * elemB, cfg.alignmentBytes);
        int64_t bSliceSize = alignUp(tk * tn * elemB, cfg.alignmentBytes);

        // Decide whether Input-Stationary A-band caching fits in SRAM.
        bool wantReuse = (mm.getReuseMode() == "stationary_a") && (numN > 1);
        int64_t bBanksWanted = (doubleBuffer.getValue() && numK >= 2) ? 2 : 1;
        bool pinA = wantReuse &&
                    (cSize + biasSize + numK * aSliceSize +
                         bBanksWanted * bSliceSize <=
                     cfg.sramBytes);

        // Decide whether Ping-Pong Double Buffering fits in SRAM.
        bool useDB = false;
        if (doubleBuffer.getValue() && numK >= 2) {
          int64_t needed = pinA ? (cSize + biasSize + numK * aSliceSize +
                                   2 * bSliceSize)
                                : (cSize + biasSize + 2 * (aSliceSize + bSliceSize));
          useDB = (needed <= cfg.sramBytes);
        }

        int64_t cSram = 0;
        int64_t biasSram = hasBias ? cSize : -1;
        int64_t cursor = cSize + biasSize;

        int64_t aBase = cursor;
        if (pinA)
          cursor += numK * aSliceSize;
        else
          cursor += (useDB ? 2 : 1) * aSliceSize;

        int64_t bBase = cursor;
        cursor += (useDB ? 2 : 1) * bSliceSize;
        sramPeak = std::max(sramPeak, cursor);

        auto aAddr = [&](int64_t kIdx) -> int64_t {
          if (pinA)
            return aBase + kIdx * aSliceSize;
          return aBase + (useDB ? (kIdx & 1) : 0) * aSliceSize;
        };
        auto bAddr = [&](int64_t kIdx) -> int64_t {
          return bBase + (useDB ? (kIdx & 1) : 0) * bSliceSize;
        };

        builder.setInsertionPoint(mm);
        Location loc = mm.getLoc();
        float aScale = mm.getLhsScale().convertToFloat();
        float bScale = mm.getRhsScale().convertToFloat();
        float outScale = mm.getOutScale().convertToFloat();

        for (int64_t m0 = 0; m0 < M; m0 += tm) {
          int64_t curM = std::min(tm, M - m0);
          for (int64_t nIdx = 0; nIdx < numN; ++nIdx) {
            int64_t n0 = nIdx * tn;
            int64_t curN = std::min(tn, N - n0);
            bool needLoadA = !pinA || (nIdx == 0);

            ZeroOp::create(builder, loc, cSram, curM, curN, 4);
            if (hasBias) {
              int64_t biasOff = biasT->base + n0 * 4;
              DMALoadOp::create(builder, loc, biasT->id, biasOff, biasSram, 1,
                                curN, biasT->cols * 4, 4, false, -1);
            }

            if (useDB) {
              // Async Ping-Pong Double Buffering across K tiles.
              auto issuePrefetch = [&](int64_t kIdx) -> SmallVector<int64_t, 2> {
                int64_t k0 = kIdx * tk;
                int64_t curK = std::min(tk, K - k0);
                SmallVector<int64_t, 2> evs;
                if (needLoadA) {
                  int64_t evA = nextEventId++;
                  int64_t aOff = aT.base + (m0 * K + k0) * elemB;
                  DMALoadOp::create(builder, loc, aT.id, aOff, aAddr(kIdx),
                                    curM, curK, K * elemB, elemB, true, evA);
                  evs.push_back(evA);
                }
                int64_t evB = nextEventId++;
                int64_t bOff = bT.base + (k0 * N + n0) * elemB;
                DMALoadOp::create(builder, loc, bT.id, bOff, bAddr(kIdx), curK,
                                  curN, N * elemB, elemB, true, evB);
                evs.push_back(evB);
                return evs;
              };

              auto currEvs = issuePrefetch(0);
              for (int64_t kIdx = 0; kIdx < numK; ++kIdx) {
                for (int64_t ev : currEvs)
                  WaitOp::create(builder, loc, ev);

                SmallVector<int64_t, 2> nextEvs;
                if (kIdx + 1 < numK)
                  nextEvs = issuePrefetch(kIdx + 1);

                int64_t curK = std::min(tk, K - kIdx * tk);
                bool isLastK = (kIdx + 1 == numK);
                MatMulTileOp::create(
                    builder, loc, aAddr(kIdx), bAddr(kIdx), cSram, curM, curN,
                    curK, isInt8, llvm::APFloat(aScale), llvm::APFloat(bScale),
                    llvm::APFloat(outScale), biasSram, mm.getHasRelu(), isLastK,
                    cSram, outIsInt8);
                currEvs = std::move(nextEvs);
              }
            } else {
              // Single-buffer synchronous K-loop.
              for (int64_t kIdx = 0; kIdx < numK; ++kIdx) {
                int64_t k0 = kIdx * tk;
                int64_t curK = std::min(tk, K - k0);
                if (needLoadA) {
                  int64_t aOff = aT.base + (m0 * K + k0) * elemB;
                  DMALoadOp::create(builder, loc, aT.id, aOff, aAddr(kIdx),
                                    curM, curK, K * elemB, elemB, false, -1);
                }
                int64_t bOff = bT.base + (k0 * N + n0) * elemB;
                DMALoadOp::create(builder, loc, bT.id, bOff, bAddr(kIdx), curK,
                                  curN, N * elemB, elemB, false, -1);

                bool isLastK = (kIdx + 1 == numK);
                MatMulTileOp::create(
                    builder, loc, aAddr(kIdx), bAddr(kIdx), cSram, curM, curN,
                    curK, isInt8, llvm::APFloat(aScale), llvm::APFloat(bScale),
                    llvm::APFloat(outScale), biasSram, mm.getHasRelu(), isLastK,
                    cSram, outIsInt8);
              }
            }

            int64_t cOff = cT.base + (m0 * N + n0) * cT.elemBytes;
            DMAStoreOp::create(builder, loc, cT.id, cOff, cSram, curM, curN,
                               N * cT.elemBytes, cT.elemBytes, false, -1);
          }
        }
      } else if (auto add = dyn_cast<AddOp>(op)) {
        emitVecOp(add, "add", add.getLhs(), add.getRhs(), add.getResult(),
                  add.getTileM(), add.getTileN(), add.getHasRelu(),
                  add.getLhsScale().convertToFloat(),
                  add.getRhsScale().convertToFloat(),
                  add.getOutScale().convertToFloat());
      } else if (auto relu = dyn_cast<ReluOp>(op)) {
        emitVecOp(relu, "relu", relu.getInput(), Value(), relu.getResult(),
                  relu.getTileM(), relu.getTileN(), false, 1.0f, 1.0f, 1.0f);
      } else if (auto q = dyn_cast<QuantizeOp>(op)) {
        emitVecOp(q, "quantize", q.getInput(), Value(), q.getResult(),
                  q.getTileM(), q.getTileN(), false, 1.0f, 1.0f,
                  q.getScale().convertToFloat());
      } else if (auto dq = dyn_cast<DequantizeOp>(op)) {
        emitVecOp(dq, "dequantize", dq.getInput(), Value(), dq.getResult(),
                  dq.getTileM(), dq.getTileN(), false,
                  dq.getScale().convertToFloat(), 1.0f, 1.0f);
      }
    }

    // 4. Replace return with empty return & erase lowered high-level ops.
    builder.setInsertionPoint(retOp);
    func::ReturnOp::create(builder, retOp.getLoc());
    retOp.erase();
    for (auto it = computeOps.rbegin(); it != computeOps.rend(); ++it)
      (*it)->erase();

    // Erase function arguments/results type since execution is now DRAM-addressed.
    while (block.getNumArguments() > 0)
      block.eraseArgument(0);
    func->removeAttr("arg_attrs");
    func->removeAttr("res_attrs");
    func.setFunctionType(builder.getFunctionType({}, {}));

    // 5. Attach lightweight DRAM tensor table and SRAM peak metadata to func.
    SmallVector<Attribute> tensorAttrs;
    tensorAttrs.reserve(dramTensors.size());
    for (const auto &t : dramTensors) {
      NamedAttrList fields;
      fields.append("id", builder.getI64IntegerAttr(t.id));
      fields.append("name", builder.getStringAttr(t.name));
      fields.append("kind", builder.getStringAttr(t.kind));
      fields.append("rows", builder.getI64IntegerAttr(t.rows));
      fields.append("cols", builder.getI64IntegerAttr(t.cols));
      fields.append("elem_bytes", builder.getI64IntegerAttr(t.elemBytes));
      fields.append("base", builder.getI64IntegerAttr(t.base));
      fields.append("size_bytes", builder.getI64IntegerAttr(t.sizeBytes));
      tensorAttrs.push_back(builder.getDictionaryAttr(fields));
    }
    func->setAttr("npu.dram_tensors", builder.getArrayAttr(tensorAttrs));
    func->setAttr("npu.dram_total_bytes",
                  builder.getI64IntegerAttr(nextDramOffset));
    func->setAttr("npu.sram_peak_bytes", builder.getI64IntegerAttr(sramPeak));
    func->setAttr("npu.target", builder.getStringAttr(cfg.target));
  }
};

} // namespace

std::unique_ptr<Pass> mlir::npu::createNPULowerToCmdPass(std::string configPath,
                                                         bool doubleBuffer) {
  return std::make_unique<NPULowerToCmdPass>(std::move(configPath),
                                             doubleBuffer);
}

void mlir::npu::registerNPUPasses() {
  mlir::registerPass([]() -> std::unique_ptr<Pass> {
    return createNPUQuantizePass();
  });
  mlir::registerPass([]() -> std::unique_ptr<Pass> {
    return createNPUTilingPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<Pass> {
    return createNPULowerToCmdPass();
  });
}
