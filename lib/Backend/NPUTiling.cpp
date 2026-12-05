#include "NPU/HardwareConfig.h"
#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "NPU/NPUPasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using namespace mlir;
using namespace mlir::npu;

namespace {

static int64_t elemSizeBytes(Type elemTy) { return elemTy.isF32() ? 4 : 1; }

static std::pair<int64_t, int64_t> flatten2D(RankedTensorType ty) {
  if (ty.getRank() == 4)
    return {ty.getDimSize(0) * ty.getDimSize(1) * ty.getDimSize(2),
            ty.getDimSize(3)};
  if (ty.getRank() == 1)
    return {1, ty.getDimSize(0)};
  return {ty.getDimSize(0), ty.getDimSize(1)};
}

//===----------------------------------------------------------------------===//
// 2D MatMul Tiling (Unchanged for DeepResMLP & MiniMobileNet compatibility)
//===----------------------------------------------------------------------===//

static std::array<int64_t, 3> chooseOptimalMatMulTile(int64_t M, int64_t N,
                                                      int64_t K,
                                                      int64_t elemBytes,
                                                      bool hasBias,
                                                      const HardwareConfig &cfg) {
  const int64_t candidates[] = {64, 32, 16};
  double bestScore = -1.0;
  std::array<int64_t, 3> best = {std::min<int64_t>(M, 16),
                                 std::min<int64_t>(N, 16),
                                 std::min<int64_t>(K, 16)};

  for (int64_t cm : candidates) {
    int64_t tm = std::min({M, cfg.nativeTileM, cm});
    for (int64_t cn : candidates) {
      int64_t tn = std::min({N, cfg.nativeTileN, cn});
      for (int64_t ck : candidates) {
        int64_t tk = std::min({K, cfg.nativeTileK, ck});
        int64_t cBytes = alignUp(tm * tn * 4, cfg.alignmentBytes);
        int64_t bBias = hasBias ? alignUp(tn * 4, cfg.alignmentBytes) : 0;
        int64_t aBytes = alignUp(tm * tk * elemBytes, cfg.alignmentBytes);
        int64_t bBytes = alignUp(tk * tn * elemBytes, cfg.alignmentBytes);
        int64_t footprint = cBytes + bBias + 2 * (aBytes + bBytes);
        if (footprint > cfg.sramBytes)
          continue;

        double ai = static_cast<double>(tm * tn * tk) /
                    static_cast<double>((tm * tk + tk * tn) * elemBytes);
        double score = ai * 1e6 + static_cast<double>(tm * tn * tk);
        if (score > bestScore) {
          bestScore = score;
          best = {tm, tn, tk};
        }
      }
    }
  }
  return best;
}

static std::pair<int64_t, int64_t> chooseVecTile(int64_t M, int64_t N,
                                                 const HardwareConfig &cfg,
                                                 bool naive) {
  if (naive)
    return {std::min<int64_t>(M, 16), std::min<int64_t>(N, 16)};
  for (int64_t side : {64, 32, 16}) {
    int64_t tm = std::min<int64_t>(M, side);
    int64_t tn = std::min<int64_t>(N, side);
    int64_t tileBytes = alignUp(tm * tn * 4, cfg.alignmentBytes);
    if (3 * tileBytes <= cfg.sramBytes)
      return {tm, tn};
  }
  return {std::min<int64_t>(M, 16), std::min<int64_t>(N, 16)};
}

//===----------------------------------------------------------------------===//
// 4D Conv2D Tiling & Overlap Cost Model (SRAM-aware, H-first, Halo-aware)
//===----------------------------------------------------------------------===//

struct ConvTileDecision {
  int64_t th = 1;
  int64_t tw = 1;
  int64_t tco = 1;
  int64_t tci = 1;
  std::string reuseMode = "none";
};

static std::vector<int64_t> buildCandidates(int64_t limit,
                                            std::initializer_list<int64_t> base) {
  std::vector<int64_t> cands;
  cands.push_back(limit);
  for (int64_t v : base) {
    if (v < limit)
      cands.push_back(v);
  }
  std::sort(cands.begin(), cands.end(), std::greater<int64_t>());
  cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
  return cands;
}

static ConvTileDecision chooseOptimalConv2DTile(int64_t Ho, int64_t Wo,
                                                int64_t Co, int64_t Ci,
                                                int64_t Kh, int64_t Kw,
                                                int64_t sh, int64_t sw,
                                                int64_t elemBytes, bool hasBias,
                                                const HardwareConfig &cfg) {
  auto hCands = buildCandidates(Ho, {64, 32, 28, 16, 14, 8, 7, 4, 2, 1});
  auto wCands = buildCandidates(Wo, {112, 64, 56, 32, 28, 16, 14, 8, 7, 4});
  auto coCands = buildCandidates(Co, {128, 64, 32, 16, 8});
  auto ciCands = buildCandidates(Ci, {128, 64, 32, 16, 8});

  double bytesPerCyc = cfg.dramBandwidthGBps * 1000.0 / cfg.clockMHz;
  double macsPerCyc = (elemBytes == 1) ? static_cast<double>(cfg.int8MacsPerCycle)
                                       : static_cast<double>(cfg.fp32MacsPerCycle);
  int64_t ovlH = std::max<int64_t>(0, Kh - sh);
  int64_t ovlW = std::max<int64_t>(0, Kw - sw);
  double bestCost = std::numeric_limits<double>::infinity();
  ConvTileDecision best{std::min<int64_t>(Ho, 8), std::min<int64_t>(Wo, 8),
                        std::min<int64_t>(Co, 16), std::min<int64_t>(Ci, 16),
                        "none"};

  for (int64_t th : hCands) {
    int64_t thIn = (th - 1) * sh + Kh;
    int64_t nh = (Ho + th - 1) / th;
    for (int64_t tw : wCands) {
      int64_t twIn = (tw - 1) * sw + Kw;
      int64_t nw = (Wo + tw - 1) / tw;
      for (int64_t tco : coCands) {
        int64_t nco = (Co + tco - 1) / tco;
        int64_t accBytes = alignUp(tco * th * tw * 4, cfg.alignmentBytes);
        int64_t biasBytes = hasBias ? alignUp(tco * 4, cfg.alignmentBytes) : 0;
        if (accBytes + biasBytes >= cfg.sramBytes)
          continue;

        for (int64_t tci : ciCands) {
          int64_t nci = (Ci + tci - 1) / tci;
          int64_t inBytes = alignUp(tci * thIn * twIn * elemBytes,
                                    cfg.alignmentBytes);
          int64_t wBytes = alignUp(tco * tci * Kh * Kw * elemBytes,
                                   cfg.alignmentBytes);

          bool weightStationary = (nci == 1);
          int64_t dbBanksIn = (weightStationary ? (nh * nw >= 2 ? 2 : 1)
                                                : (nci >= 2 ? 2 : 1));
          int64_t dbBanksW = weightStationary ? 1 : (nci >= 2 ? 2 : 1);
          int64_t footprint =
              accBytes + biasBytes + dbBanksIn * inBytes + dbBanksW * wBytes;
          if (footprint > cfg.sramBytes)
            continue;

          // Exact spatial input area including inter-tile Halo overlap seams.
          bool canHaloReuse = weightStationary && (tw == Wo) && (ovlH > 0) && (nh >= 2);
          double effH = static_cast<double>(Ho * sh) +
                        (canHaloReuse ? 0.0 : static_cast<double>((nh - 1) * ovlH));
          double effW = static_cast<double>(Wo * sw + (nw - 1) * ovlW);
          double totalInBytes = static_cast<double>(nco) * Ci * effH * effW * elemBytes;
          double totalWBytes =
              weightStationary
                  ? static_cast<double>(Co * Ci * Kh * Kw * elemBytes)
                  : static_cast<double>(nh * nw) * Co * Ci * Kh * Kw * elemBytes;
          double totalTiles = static_cast<double>(nco * nh * nw * nci);
          double dmaOps =
              weightStationary
                  ? static_cast<double>(nco) * (1.0 + nh * nw) + static_cast<double>(nco * nh * nw)
                  : totalTiles * 2.0 + static_cast<double>(nco * nh * nw);

          double dmaCycles = (totalInBytes + totalWBytes) / bytesPerCyc +
                             dmaOps * cfg.dmaSetupCycles;
          double compSetupCycles = totalTiles * cfg.computeSetupCycles;
          // Penalize W-splits that break NCHW row contiguity & cause 2D Halo seams.
          double wSplitPenalty = (tw < Wo) ? (static_cast<double>(nh * nw) * cfg.dmaSetupCycles * 1.5) : 0.0;
          double cost = dmaCycles + compSetupCycles + wSplitPenalty +
                        (static_cast<double>(Co * Ho * Wo) * Ci * Kh * Kw / macsPerCyc) * 0.0;

          if (cost < bestCost) {
            bestCost = cost;
            std::string rmode;
            if (canHaloReuse)
              rmode = "weight_stationary_halo";
            else if (weightStationary)
              rmode = "weight_stationary";
            else
              rmode = "stream_ci";
            best = {th, tw, tco, tci, rmode};
          }
        }
      }
    }
  }
  return best;
}

static std::array<int64_t, 3> choosePoolTile(int64_t C, int64_t Ho, int64_t Wo,
                                             int64_t kh, int64_t kw, int64_t sh,
                                             int64_t sw, int64_t elemBytes,
                                             const HardwareConfig &cfg,
                                             bool naive) {
  if (naive)
    return {std::min<int64_t>(Ho, 16), std::min<int64_t>(Wo, 16),
            std::min<int64_t>(C, 16)};

  auto hCands = buildCandidates(Ho, {64, 32, 28, 16, 14, 8, 7, 4});
  auto wCands = buildCandidates(Wo, {112, 64, 56, 32, 28, 16, 14, 8, 7});
  auto cCands = buildCandidates(C, {128, 64, 32, 16});

  for (int64_t tc : cCands) {
    for (int64_t tw : wCands) {
      int64_t twIn = (tw - 1) * sw + kw;
      for (int64_t th : hCands) {
        int64_t thIn = (th - 1) * sh + kh;
        int64_t inB = alignUp(tc * thIn * twIn * elemBytes, cfg.alignmentBytes);
        int64_t outB = alignUp(tc * th * tw * elemBytes, cfg.alignmentBytes);
        if (inB + outB <= cfg.sramBytes)
          return {th, tw, tc};
      }
    }
  }
  return {std::min<int64_t>(Ho, 8), std::min<int64_t>(Wo, 8),
          std::min<int64_t>(C, 16)};
}

struct NPUTilingPass final
    : PassWrapper<NPUTilingPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NPUTilingPass)

  NPUTilingPass() = default;
  NPUTilingPass(std::string cfgPath, std::string tileMode) {
    config = std::move(cfgPath);
    mode = std::move(tileMode);
  }
  NPUTilingPass(const NPUTilingPass &other) : PassWrapper(other) {}

  StringRef getArgument() const override { return "npu-tiling"; }
  StringRef getDescription() const override {
    return "Select MatMul/Conv2D/Pool/Vector tile sizes and on-chip SRAM reuse mode";
  }

  Option<std::string> config{*this, "config",
                             llvm::cl::desc("Hardware target JSON")};
  Option<std::string> mode{
      *this, "mode",
      llvm::cl::desc("Tiling strategy: naive or optimized (SRAM-aware)"),
      llvm::cl::init("optimized")};

  void runOnOperation() override {
    auto cfgOrErr = loadHardwareConfig(config.getValue());
    if (!cfgOrErr) {
      getOperation().emitError() << llvm::toString(cfgOrErr.takeError());
      signalPassFailure();
      return;
    }
    const HardwareConfig &cfg = *cfgOrErr;
    bool naive = (mode.getValue() == "naive");
    Builder builder(&getContext());

    getOperation().walk([&](Operation *op) {
      if (auto mm = dyn_cast<MatMulOp>(op)) {
        auto lhsTy = mm.getLhs().getType();
        auto rhsTy = mm.getRhs().getType();
        int64_t M = lhsTy.getDimSize(0), K = lhsTy.getDimSize(1),
                N = rhsTy.getDimSize(1);
        int64_t elemB = elemSizeBytes(lhsTy.getElementType());

        int64_t tm, tn, tk;
        if (naive) {
          tm = std::min<int64_t>(M, 16);
          tn = std::min<int64_t>(N, 16);
          tk = std::min<int64_t>(K, 16);
          mm.setReuseModeAttr(builder.getStringAttr("none"));
        } else {
          auto tile = chooseOptimalMatMulTile(M, N, K, elemB,
                                              mm.getBias() != nullptr, cfg);
          tm = tile[0];
          tn = tile[1];
          tk = tile[2];
          mm.setReuseModeAttr(builder.getStringAttr("stationary_a"));
        }
        mm.setTileMAttr(builder.getI64IntegerAttr(tm));
        mm.setTileNAttr(builder.getI64IntegerAttr(tn));
        mm.setTileKAttr(builder.getI64IntegerAttr(tk));
      } else if (auto conv = dyn_cast<Conv2DOp>(op)) {
        auto inTy = conv.getInput().getType();
        auto wTy = conv.getWeight().getType();
        auto outTy = conv.getResult().getType();
        int64_t Ci = inTy.getDimSize(1);
        int64_t Co = wTy.getDimSize(0), Kh = wTy.getDimSize(2),
                Kw = wTy.getDimSize(3);
        int64_t Ho = outTy.getDimSize(2), Wo = outTy.getDimSize(3);
        int64_t sh = conv.getStrideH(), sw = conv.getStrideW();
        int64_t elemB = elemSizeBytes(inTy.getElementType());

        ConvTileDecision dec;
        if (naive) {
          dec.th = std::min<int64_t>(Ho, 16);
          dec.tw = std::min<int64_t>(Wo, 16);
          dec.tco = std::min<int64_t>(Co, 16);
          dec.tci = std::min<int64_t>(Ci, 16);
          dec.reuseMode = "none";
        } else {
          dec = chooseOptimalConv2DTile(Ho, Wo, Co, Ci, Kh, Kw, sh, sw, elemB,
                                        conv.getBias() != nullptr, cfg);
        }
        conv.setTileHAttr(builder.getI64IntegerAttr(dec.th));
        conv.setTileWAttr(builder.getI64IntegerAttr(dec.tw));
        conv.setTileCoAttr(builder.getI64IntegerAttr(dec.tco));
        conv.setTileCiAttr(builder.getI64IntegerAttr(dec.tci));
        conv.setReuseModeAttr(builder.getStringAttr(dec.reuseMode));
      } else if (auto pool = dyn_cast<MaxPool2DOp>(op)) {
        auto outTy = pool.getResult().getType();
        int64_t C = outTy.getDimSize(1), Ho = outTy.getDimSize(2),
                Wo = outTy.getDimSize(3);
        int64_t elemB = elemSizeBytes(outTy.getElementType());
        auto t = choosePoolTile(C, Ho, Wo, pool.getKernelH(), pool.getKernelW(),
                                pool.getStrideH(), pool.getStrideW(), elemB,
                                cfg, naive);
        pool.setTileHAttr(builder.getI64IntegerAttr(t[0]));
        pool.setTileWAttr(builder.getI64IntegerAttr(t[1]));
        pool.setTileCAttr(builder.getI64IntegerAttr(t[2]));
      } else if (auto add = dyn_cast<AddOp>(op)) {
        auto [M, N] = flatten2D(add.getResult().getType());
        auto [tm, tn] = chooseVecTile(M, N, cfg, naive);
        add.setTileMAttr(builder.getI64IntegerAttr(tm));
        add.setTileNAttr(builder.getI64IntegerAttr(tn));
      } else if (auto relu = dyn_cast<ReluOp>(op)) {
        auto [M, N] = flatten2D(relu.getResult().getType());
        auto [tm, tn] = chooseVecTile(M, N, cfg, naive);
        relu.setTileMAttr(builder.getI64IntegerAttr(tm));
        relu.setTileNAttr(builder.getI64IntegerAttr(tn));
      } else if (auto q = dyn_cast<QuantizeOp>(op)) {
        auto [M, N] = flatten2D(q.getResult().getType());
        auto [tm, tn] = chooseVecTile(M, N, cfg, naive);
        q.setTileMAttr(builder.getI64IntegerAttr(tm));
        q.setTileNAttr(builder.getI64IntegerAttr(tn));
      } else if (auto dq = dyn_cast<DequantizeOp>(op)) {
        auto [M, N] = flatten2D(dq.getResult().getType());
        auto [tm, tn] = chooseVecTile(M, N, cfg, naive);
        dq.setTileMAttr(builder.getI64IntegerAttr(tm));
        dq.setTileNAttr(builder.getI64IntegerAttr(tn));
      }
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::npu::createNPUTilingPass(std::string configPath,
                                                     std::string mode) {
  return std::make_unique<NPUTilingPass>(std::move(configPath),
                                         std::move(mode));
}
