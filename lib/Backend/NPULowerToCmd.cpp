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
  std::vector<int64_t> shape;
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
  if (ty.getRank() == 4)
    return {ty.getDimSize(0) * ty.getDimSize(1) * ty.getDimSize(2),
            ty.getDimSize(3)};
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
      llvm::cl::desc("Enable ping-pong SRAM double buffering, Halo reuse & async DMA"),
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
      std::vector<int64_t> shape(rty.getShape().begin(), rty.getShape().end());
      dramTensors.push_back({id, name.str(), kind.str(), std::move(shape), rows,
                             cols, eb, nextDramOffset, size});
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
      } else if (auto wOp = dyn_cast<WeightOp>(&op)) {
        std::string name = "weight_" + std::to_string(dramTensors.size());
        if (auto attr = wOp->getAttrOfType<StringAttr>("onnx.name"))
          name = attr.getValue().str();
        int64_t tid = allocDRAM(wOp.getResult(), name, "constant");
        wOp->setAttr("npu.tensor_id", builder.getI64IntegerAttr(tid));
      } else if (isa<MatMulOp, Conv2DOp, MaxPool2DOp, AddOp, ReluOp, QuantizeOp,
                     DequantizeOp>(&op)) {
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
    int64_t convInNoHaloBytes = 0;

    // Helper: emit 2D tiled vector op (works for both 2D and flattened 4D NCHW).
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
        // Unchanged 2D MatMul lowering (100% compatible with DeepResMLP & MiniMobileNet).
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

        int64_t cSize = alignUp(tm * tn * 4, cfg.alignmentBytes);
        int64_t biasSize = hasBias ? alignUp(tn * 4, cfg.alignmentBytes) : 0;
        int64_t aSliceSize = alignUp(tm * tk * elemB, cfg.alignmentBytes);
        int64_t bSliceSize = alignUp(tk * tn * elemB, cfg.alignmentBytes);

        bool wantReuse = (mm.getReuseMode() == "stationary_a") && (numN > 1);
        int64_t bBanksWanted = (doubleBuffer.getValue() && numK >= 2) ? 2 : 1;
        bool pinA = wantReuse &&
                    (cSize + biasSize + numK * aSliceSize +
                         bBanksWanted * bSliceSize <=
                     cfg.sramBytes);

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
      } else if (auto conv = dyn_cast<Conv2DOp>(op)) {
        // 4D NCHW Conv2D lowering with exact Overlap/Padding, Weight-Stationary,
        // Halo Line-Buffer Reuse, and Ping-Pong Double Buffering.
        const auto &inT = dramTensors[tensorIdMap[conv.getInput()]];
        const auto &wT = dramTensors[tensorIdMap[conv.getWeight()]];
        const auto &outT = dramTensors[tensorIdMap[conv.getResult()]];
        bool hasBias = (conv.getBias() != nullptr);
        const DRAMTensor *biasT =
            hasBias ? &dramTensors[tensorIdMap[conv.getBias()]] : nullptr;

        int64_t Ci = inT.shape[1], Hi = inT.shape[2], Wi = inT.shape[3];
        int64_t Co = wT.shape[0], Kh = wT.shape[2], Kw = wT.shape[3];
        int64_t Ho = outT.shape[2], Wo = outT.shape[3];
        int64_t sh = conv.getStrideH(), sw = conv.getStrideW();
        int64_t ph = conv.getPadH(), pw = conv.getPadW();

        int64_t th = conv.getTileH() > 0 ? conv.getTileH() : std::min<int64_t>(Ho, 16);
        int64_t tw = conv.getTileW() > 0 ? conv.getTileW() : std::min<int64_t>(Wo, 16);
        int64_t tco = conv.getTileCo() > 0 ? conv.getTileCo() : std::min<int64_t>(Co, 16);
        int64_t tci = conv.getTileCi() > 0 ? conv.getTileCi() : std::min<int64_t>(Ci, 16);

        int64_t numH = (Ho + th - 1) / th;
        int64_t numW = (Wo + tw - 1) / tw;
        int64_t numCo = (Co + tco - 1) / tco;
        int64_t numCi = (Ci + tci - 1) / tci;
        int64_t elemB = inT.elemBytes;
        bool isInt8 = (elemB == 1);
        bool outIsInt8 = (outT.elemBytes == 1);

        int64_t maxThIn = (th - 1) * sh + Kh;
        int64_t maxTwIn = (tw - 1) * sw + Kw;
        int64_t cSize = alignUp(tco * th * tw * 4, cfg.alignmentBytes);
        int64_t biasSize = hasBias ? alignUp(tco * 4, cfg.alignmentBytes) : 0;
        int64_t inSliceSize = alignUp(tci * maxThIn * maxTwIn * elemB,
                                      cfg.alignmentBytes);
        int64_t wSliceSize = alignUp(tco * tci * Kh * Kw * elemB,
                                     cfg.alignmentBytes);

        bool weightStationary = (numCi == 1) && (conv.getReuseMode() != "none");
        bool wantDB = doubleBuffer.getValue();
        bool useDB = false;
        if (wantDB) {
          if (weightStationary && numH * numW >= 2) {
            useDB = (cSize + biasSize + 2 * inSliceSize + wSliceSize <=
                     cfg.sramBytes);
          } else if (!weightStationary && numCi >= 2) {
            useDB = (cSize + biasSize + 2 * (inSliceSize + wSliceSize) <=
                     cfg.sramBytes);
          }
        }

        // Halo Line-Buffer Reuse: active on H-only tiling (numW==1) with
        // overlapH = Kh - sh > 0 when doubleBuffer (O3/O4) is enabled!
        int64_t overlapH = std::max<int64_t>(0, Kh - sh);
        bool useHaloReuse = weightStationary && useDB && (numW == 1) &&
                            (overlapH > 0) && (numH >= 2);

        int64_t cSram = 0;
        int64_t biasSram = hasBias ? cSize : -1;
        int64_t cursor = cSize + biasSize;
        int64_t inBase = cursor;
        cursor += (useDB ? 2 : 1) * inSliceSize;
        int64_t wBase = cursor;
        int64_t wBanks = (weightStationary || !useDB) ? 1 : 2;
        cursor += wBanks * wSliceSize;
        sramPeak = std::max(sramPeak, cursor);

        // Track ideal zero-halo input DRAM traffic for exact Halo% reporting.
        convInNoHaloBytes += numCo * Ci * Hi * Wi * elemB;

        builder.setInsertionPoint(conv);
        Location loc = conv.getLoc();
        float inScale = conv.getInScale().convertToFloat();
        float wScale = conv.getWeightScale().convertToFloat();
        float outScale = conv.getOutScale().convertToFloat();

        auto emitWeightLoad = [&](int64_t co0, int64_t curCo, int64_t ci0,
                                  int64_t curCi, int64_t wSram, bool asyncF,
                                  int64_t evId) {
          // Weight shape is [Co, Ci, Kh, Kw]; treat as 3D [Co, Ci, Kh*Kw].
          DMALoad3DOp::create(builder, loc, wT.id, co0, ci0, 0, curCo, curCi,
                              Kh * Kw, Ci, Kh * Kw, wSram, 0, 0, 0, 0, curCi,
                              Kh * Kw, 0, -1, 0, 0, elemB, "conv_w", asyncF,
                              evId);
        };

        auto emitInputLoad = [&](int64_t ci0, int64_t curCi, int64_t h0,
                                 int64_t curH, int64_t w0, int64_t curW,
                                 int64_t inSram, bool asyncF, int64_t evId,
                                 bool haloReuseNow, int64_t prevHRaw1,
                                 int64_t prevSram, int64_t prevDstH) {
          int64_t hRaw0 = h0 * sh - ph;
          int64_t hRaw1 = (h0 + curH - 1) * sh + Kh - ph;
          int64_t wRaw0 = w0 * sw - pw;
          int64_t wRaw1 = (w0 + curW - 1) * sw + Kw - pw;
          int64_t dstH = hRaw1 - hRaw0;
          int64_t dstW = wRaw1 - wRaw0;

          int64_t wIn0 = std::max<int64_t>(0, wRaw0);
          int64_t wIn1 = std::min<int64_t>(Wi, wRaw1);
          int64_t padL = std::max<int64_t>(0, -wRaw0);
          int64_t padR = std::max<int64_t>(0, wRaw1 - Wi);

          if (haloReuseNow) {
            int64_t newIn0 = std::clamp<int64_t>(prevHRaw1, 0, Hi);
            int64_t newIn1 = std::clamp<int64_t>(hRaw1, 0, Hi);
            int64_t hSz = std::max<int64_t>(0, newIn1 - newIn0);
            int64_t padT = std::max<int64_t>(0, -prevHRaw1);
            int64_t padB = std::max<int64_t>(0, hRaw1 - Hi);
            DMALoad3DOp::create(builder, loc, inT.id, ci0, newIn0, wIn0, curCi,
                                hSz, std::max<int64_t>(0, wIn1 - wIn0), Hi, Wi,
                                inSram, padT, padB, padL, padR, dstH, dstW,
                                overlapH, prevSram, prevDstH, overlapH, elemB,
                                "conv_in", asyncF, evId);
          } else {
            int64_t hIn0 = std::max<int64_t>(0, hRaw0);
            int64_t hIn1 = std::min<int64_t>(Hi, hRaw1);
            int64_t padT = std::max<int64_t>(0, -hRaw0);
            int64_t padB = std::max<int64_t>(0, hRaw1 - Hi);
            DMALoad3DOp::create(builder, loc, inT.id, ci0, hIn0, wIn0, curCi,
                                std::max<int64_t>(0, hIn1 - hIn0),
                                std::max<int64_t>(0, wIn1 - wIn0), Hi, Wi,
                                inSram, padT, padB, padL, padR, dstH, dstW, 0,
                                -1, 0, 0, elemB, "conv_in", asyncF, evId);
          }
          return std::pair<int64_t, int64_t>{hRaw1, dstH};
        };

        if (weightStationary) {
          // Path A (numCi == 1): Load weights ONCE per co-block, sweep spatial tiles!
          for (int64_t coIdx = 0; coIdx < numCo; ++coIdx) {
            int64_t co0 = coIdx * tco;
            int64_t curCo = std::min(tco, Co - co0);
            emitWeightLoad(co0, curCo, 0, Ci, wBase, false, -1);
            if (hasBias) {
              DMALoadOp::create(builder, loc, biasT->id,
                                biasT->base + co0 * 4, biasSram, 1, curCo,
                                biasT->cols * 4, 4, false, -1);
            }

            int64_t totalSpatial = numH * numW;
            auto getHW = [&](int64_t sIdx) -> std::array<int64_t, 4> {
              int64_t hIdx = sIdx / numW, wIdx = sIdx % numW;
              int64_t h0 = hIdx * th, curH = std::min(th, Ho - h0);
              int64_t w0 = wIdx * tw, curW = std::min(tw, Wo - w0);
              return {h0, curH, w0, curW};
            };

            if (useDB) {
              int64_t prevHRaw1 = 0, prevDstH = 0, prevSram = -1;
              auto issueSpatial = [&](int64_t sIdx) -> int64_t {
                auto [h0, curH, w0, curW] = getHW(sIdx);
                int64_t ev = nextEventId++;
                int64_t bankAddr = inBase + (sIdx & 1) * inSliceSize;
                bool reuseNow = useHaloReuse && (sIdx > 0);
                auto [hr1, dh] = emitInputLoad(
                    0, Ci, h0, curH, w0, curW, bankAddr, true, ev, reuseNow,
                    prevHRaw1, prevSram, prevDstH);
                prevHRaw1 = hr1;
                prevDstH = dh;
                prevSram = bankAddr;
                return ev;
              };

              int64_t currEv = issueSpatial(0);
              for (int64_t sIdx = 0; sIdx < totalSpatial; ++sIdx) {
                WaitOp::create(builder, loc, currEv);
                int64_t nextEv = -1;
                if (sIdx + 1 < totalSpatial)
                  nextEv = issueSpatial(sIdx + 1);

                auto [h0, curH, w0, curW] = getHW(sIdx);
                int64_t dstH = (curH - 1) * sh + Kh;
                int64_t dstW = (curW - 1) * sw + Kw;
                int64_t bankAddr = inBase + (sIdx & 1) * inSliceSize;

                ZeroOp::create(builder, loc, cSram, curCo * curH, curW, 4);
                Conv2DTileOp::create(
                    builder, loc, bankAddr, wBase, cSram, Ci, dstH, dstW, curCo,
                    curH, curW, Kh, Kw, sh, sw, isInt8, llvm::APFloat(inScale),
                    llvm::APFloat(wScale), llvm::APFloat(outScale), biasSram,
                    conv.getHasRelu(), true, cSram, outIsInt8);
                DMAStore3DOp::create(builder, loc, outT.id, co0, h0, w0, curCo,
                                     curH, curW, Ho, Wo, cSram, outT.elemBytes,
                                     false, -1);
                currEv = nextEv;
              }
            } else {
              for (int64_t sIdx = 0; sIdx < totalSpatial; ++sIdx) {
                auto [h0, curH, w0, curW] = getHW(sIdx);
                int64_t dstH = (curH - 1) * sh + Kh;
                int64_t dstW = (curW - 1) * sw + Kw;
                emitInputLoad(0, Ci, h0, curH, w0, curW, inBase, false, -1,
                              false, 0, -1, 0);
                ZeroOp::create(builder, loc, cSram, curCo * curH, curW, 4);
                Conv2DTileOp::create(
                    builder, loc, inBase, wBase, cSram, Ci, dstH, dstW, curCo,
                    curH, curW, Kh, Kw, sh, sw, isInt8, llvm::APFloat(inScale),
                    llvm::APFloat(wScale), llvm::APFloat(outScale), biasSram,
                    conv.getHasRelu(), true, cSram, outIsInt8);
                DMAStore3DOp::create(builder, loc, outT.id, co0, h0, w0, curCo,
                                     curH, curW, Ho, Wo, cSram, outT.elemBytes,
                                     false, -1);
              }
            }
          }
        } else {
          // Path B (numCi > 1 or naive): Output-Stationary C across ci-loop.
          for (int64_t coIdx = 0; coIdx < numCo; ++coIdx) {
            int64_t co0 = coIdx * tco;
            int64_t curCo = std::min(tco, Co - co0);
            if (hasBias) {
              DMALoadOp::create(builder, loc, biasT->id,
                                biasT->base + co0 * 4, biasSram, 1, curCo,
                                biasT->cols * 4, 4, false, -1);
            }
            for (int64_t hIdx = 0; hIdx < numH; ++hIdx) {
              int64_t h0 = hIdx * th;
              int64_t curH = std::min(th, Ho - h0);
              int64_t dstH = (curH - 1) * sh + Kh;
              for (int64_t wIdx = 0; wIdx < numW; ++wIdx) {
                int64_t w0 = wIdx * tw;
                int64_t curW = std::min(tw, Wo - w0);
                int64_t dstW = (curW - 1) * sw + Kw;

                ZeroOp::create(builder, loc, cSram, curCo * curH, curW, 4);

                if (useDB) {
                  auto issueCi = [&](int64_t ciIdx) -> std::pair<int64_t, int64_t> {
                    int64_t ci0 = ciIdx * tci;
                    int64_t curCi = std::min(tci, Ci - ci0);
                    int64_t evIn = nextEventId++, evW = nextEventId++;
                    int64_t inA = inBase + (ciIdx & 1) * inSliceSize;
                    int64_t wA = wBase + (ciIdx & 1) * wSliceSize;
                    emitInputLoad(ci0, curCi, h0, curH, w0, curW, inA, true,
                                  evIn, false, 0, -1, 0);
                    emitWeightLoad(co0, curCo, ci0, curCi, wA, true, evW);
                    return {evIn, evW};
                  };

                  auto [evIn, evW] = issueCi(0);
                  for (int64_t ciIdx = 0; ciIdx < numCi; ++ciIdx) {
                    WaitOp::create(builder, loc, evIn);
                    WaitOp::create(builder, loc, evW);
                    std::pair<int64_t, int64_t> nextEvs{-1, -1};
                    if (ciIdx + 1 < numCi)
                      nextEvs = issueCi(ciIdx + 1);

                    int64_t ci0 = ciIdx * tci;
                    int64_t curCi = std::min(tci, Ci - ci0);
                    int64_t inA = inBase + (ciIdx & 1) * inSliceSize;
                    int64_t wA = wBase + (ciIdx & 1) * wSliceSize;
                    bool isLastCi = (ciIdx + 1 == numCi);
                    Conv2DTileOp::create(
                        builder, loc, inA, wA, cSram, curCi, dstH, dstW, curCo,
                        curH, curW, Kh, Kw, sh, sw, isInt8,
                        llvm::APFloat(inScale), llvm::APFloat(wScale),
                        llvm::APFloat(outScale), biasSram, conv.getHasRelu(),
                        isLastCi, cSram, outIsInt8);
                    evIn = nextEvs.first;
                    evW = nextEvs.second;
                  }
                } else {
                  for (int64_t ciIdx = 0; ciIdx < numCi; ++ciIdx) {
                    int64_t ci0 = ciIdx * tci;
                    int64_t curCi = std::min(tci, Ci - ci0);
                    emitInputLoad(ci0, curCi, h0, curH, w0, curW, inBase, false,
                                  -1, false, 0, -1, 0);
                    emitWeightLoad(co0, curCo, ci0, curCi, wBase, false, -1);
                    bool isLastCi = (ciIdx + 1 == numCi);
                    Conv2DTileOp::create(
                        builder, loc, inBase, wBase, cSram, curCi, dstH, dstW,
                        curCo, curH, curW, Kh, Kw, sh, sw, isInt8,
                        llvm::APFloat(inScale), llvm::APFloat(wScale),
                        llvm::APFloat(outScale), biasSram, conv.getHasRelu(),
                        isLastCi, cSram, outIsInt8);
                  }
                }

                DMAStore3DOp::create(builder, loc, outT.id, co0, h0, w0, curCo,
                                     curH, curW, Ho, Wo, cSram, outT.elemBytes,
                                     false, -1);
              }
            }
          }
        }
      } else if (auto pool = dyn_cast<MaxPool2DOp>(op)) {
        const auto &inT = dramTensors[tensorIdMap[pool.getInput()]];
        const auto &outT = dramTensors[tensorIdMap[pool.getResult()]];
        int64_t C = inT.shape[1], Hi = inT.shape[2], Wi = inT.shape[3];
        int64_t Ho = outT.shape[2], Wo = outT.shape[3];
        int64_t kh = pool.getKernelH(), kw = pool.getKernelW();
        int64_t sh = pool.getStrideH(), sw = pool.getStrideW();
        int64_t ph = pool.getPadH(), pw = pool.getPadW();

        int64_t th = pool.getTileH() > 0 ? pool.getTileH() : std::min<int64_t>(Ho, 16);
        int64_t tw = pool.getTileW() > 0 ? pool.getTileW() : std::min<int64_t>(Wo, 16);
        int64_t tc = pool.getTileC() > 0 ? pool.getTileC() : std::min<int64_t>(C, 16);
        int64_t elemB = inT.elemBytes;
        bool isInt8 = (elemB == 1);

        int64_t inSram = 0;
        int64_t inBufSize = alignUp(tc * ((th - 1) * sh + kh) *
                                        ((tw - 1) * sw + kw) * elemB,
                                    cfg.alignmentBytes);
        int64_t outSram = inBufSize;
        int64_t outBufSize = alignUp(tc * th * tw * elemB, cfg.alignmentBytes);
        sramPeak = std::max(sramPeak, outSram + outBufSize);

        builder.setInsertionPoint(pool);
        Location loc = pool.getLoc();
        for (int64_t c0 = 0; c0 < C; c0 += tc) {
          int64_t curC = std::min(tc, C - c0);
          for (int64_t h0 = 0; h0 < Ho; h0 += th) {
            int64_t curH = std::min(th, Ho - h0);
            int64_t hRaw0 = h0 * sh - ph;
            int64_t hRaw1 = (h0 + curH - 1) * sh + kh - ph;
            int64_t hIn0 = std::max<int64_t>(0, hRaw0);
            int64_t hIn1 = std::min<int64_t>(Hi, hRaw1);
            int64_t padT = std::max<int64_t>(0, -hRaw0);
            int64_t padB = std::max<int64_t>(0, hRaw1 - Hi);
            int64_t dstH = hRaw1 - hRaw0;
            for (int64_t w0 = 0; w0 < Wo; w0 += tw) {
              int64_t curW = std::min(tw, Wo - w0);
              int64_t wRaw0 = w0 * sw - pw;
              int64_t wRaw1 = (w0 + curW - 1) * sw + kw - pw;
              int64_t wIn0 = std::max<int64_t>(0, wRaw0);
              int64_t wIn1 = std::min<int64_t>(Wi, wRaw1);
              int64_t padL = std::max<int64_t>(0, -wRaw0);
              int64_t padR = std::max<int64_t>(0, wRaw1 - Wi);
              int64_t dstW = wRaw1 - wRaw0;

              DMALoad3DOp::create(builder, loc, inT.id, c0, hIn0, wIn0, curC,
                                  std::max<int64_t>(0, hIn1 - hIn0),
                                  std::max<int64_t>(0, wIn1 - wIn0), Hi, Wi,
                                  inSram, padT, padB, padL, padR, dstH, dstW, 0,
                                  -1, 0, 0, elemB, "pool_in", false, -1);
              MaxPool2DTileOp::create(builder, loc, inSram, outSram, curC, dstH,
                                      dstW, curH, curW, kh, kw, sh, sw, isInt8);
              DMAStore3DOp::create(builder, loc, outT.id, c0, h0, w0, curC,
                                   curH, curW, Ho, Wo, outSram, elemB, false,
                                   -1);
            }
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
      fields.append("shape", builder.getI64ArrayAttr(t.shape));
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
    func->setAttr("npu.conv_in_no_halo_bytes",
                  builder.getI64IntegerAttr(convInNoHaloBytes));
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
