#include "NPU/HardwareConfig.h"
#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "NPU/NPUPasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>
#include <array>

using namespace mlir;
using namespace mlir::npu;

namespace {

static int64_t elemSizeBytes(Type elemTy) { return elemTy.isF32() ? 4 : 1; }

// Search largest hardware-aligned (tm, tn, tk) maximizing arithmetic intensity
// while fitting ping-pong double buffers inside SRAM capacity.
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
        // Reserve room for double-buffered A/B so backend pipelining fits.
        int64_t footprint = cBytes + bBias + 2 * (aBytes + bBytes);
        if (footprint > cfg.sramBytes)
          continue;

        // Score by arithmetic intensity (MACs per loaded byte), tie-break by volume.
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
    return "Select MatMul/Vector tile sizes and on-chip SRAM reuse mode";
  }

  Option<std::string> config{*this, "config",
                             llvm::cl::desc("Hardware target JSON")};
  Option<std::string> mode{
      *this, "mode",
      llvm::cl::desc("Tiling strategy: naive (16^3) or optimized (SRAM-aware)"),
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
      } else if (auto add = dyn_cast<AddOp>(op)) {
        auto ty = add.getResult().getType();
        auto [tm, tn] = chooseVecTile(ty.getDimSize(0), ty.getDimSize(1), cfg, naive);
        add.setTileMAttr(builder.getI64IntegerAttr(tm));
        add.setTileNAttr(builder.getI64IntegerAttr(tn));
      } else if (auto relu = dyn_cast<ReluOp>(op)) {
        auto ty = relu.getResult().getType();
        auto [tm, tn] = chooseVecTile(ty.getDimSize(0), ty.getDimSize(1), cfg, naive);
        relu.setTileMAttr(builder.getI64IntegerAttr(tm));
        relu.setTileNAttr(builder.getI64IntegerAttr(tn));
      } else if (auto q = dyn_cast<QuantizeOp>(op)) {
        auto ty = q.getResult().getType();
        auto [tm, tn] = chooseVecTile(ty.getDimSize(0), ty.getDimSize(1), cfg, naive);
        q.setTileMAttr(builder.getI64IntegerAttr(tm));
        q.setTileNAttr(builder.getI64IntegerAttr(tn));
      } else if (auto dq = dyn_cast<DequantizeOp>(op)) {
        auto ty = dq.getResult().getType();
        auto [tm, tn] = chooseVecTile(ty.getDimSize(0), ty.getDimSize(1), cfg, naive);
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
