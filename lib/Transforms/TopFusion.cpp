#include "Top/TopDialect.h"
#include "Top/TopOps.h"
#include "Top/TopPasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
using namespace mlir::top;

namespace {

static void preserveOnnxName(Operation *from, Operation *to) {
  if (auto name = from->getAttr("onnx.name"))
    to->setAttr("onnx.name", name);
}

static bool is1DBias(Value v) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  return ty && ty.getRank() == 1;
}

// Pattern 1 (highest priority): MatMul + 1D Bias + ReLU -> FusedMatMul(has_relu=true)
struct FuseMatMulBiasRelu : OpRewritePattern<ReluOp> {
  FuseMatMulBiasRelu(MLIRContext *ctx) : OpRewritePattern(ctx, /*benefit=*/4) {}

  LogicalResult matchAndRewrite(ReluOp relu,
                                PatternRewriter &rewriter) const override {
    auto add = relu.getInput().getDefiningOp<AddOp>();
    if (!add || !add.getResult().hasOneUse() || !is1DBias(add.getRhs()))
      return failure();
    auto mm = add.getLhs().getDefiningOp<MatMulOp>();
    if (!mm || !mm.getResult().hasOneUse())
      return failure();

    auto fused = FusedMatMulOp::create(
        rewriter, relu.getLoc(), relu.getType(), mm.getLhs(), mm.getRhs(),
        add.getRhs(), rewriter.getBoolAttr(true));
    preserveOnnxName(relu, fused);
    rewriter.replaceOp(relu, fused.getResult());
    rewriter.eraseOp(add);
    rewriter.eraseOp(mm);
    return success();
  }
};

// Pattern 2: MatMul + 1D Bias -> FusedMatMul(has_relu=false)
struct FuseMatMulBias : OpRewritePattern<AddOp> {
  FuseMatMulBias(MLIRContext *ctx) : OpRewritePattern(ctx, /*benefit=*/3) {}

  LogicalResult matchAndRewrite(AddOp add,
                                PatternRewriter &rewriter) const override {
    if (!is1DBias(add.getRhs()))
      return failure();
    auto mm = add.getLhs().getDefiningOp<MatMulOp>();
    if (!mm || !mm.getResult().hasOneUse())
      return failure();

    auto fused = FusedMatMulOp::create(
        rewriter, add.getLoc(), add.getType(), mm.getLhs(), mm.getRhs(),
        add.getRhs(), rewriter.getBoolAttr(false));
    preserveOnnxName(add, fused);
    rewriter.replaceOp(add, fused.getResult());
    rewriter.eraseOp(mm);
    return success();
  }
};

// Pattern 3: FusedMatMul(has_relu=false) + ReLU -> FusedMatMul(has_relu=true)
struct FuseFusedMatMulRelu : OpRewritePattern<ReluOp> {
  FuseFusedMatMulRelu(MLIRContext *ctx)
      : OpRewritePattern(ctx, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(ReluOp relu,
                                PatternRewriter &rewriter) const override {
    auto fm = relu.getInput().getDefiningOp<FusedMatMulOp>();
    if (!fm || !fm.getResult().hasOneUse() || fm.getHasRelu())
      return failure();

    auto fused = FusedMatMulOp::create(
        rewriter, relu.getLoc(), relu.getType(), fm.getLhs(), fm.getRhs(),
        fm.getBias(), rewriter.getBoolAttr(true));
    preserveOnnxName(relu, fused);
    rewriter.replaceOp(relu, fused.getResult());
    rewriter.eraseOp(fm);
    return success();
  }
};

// Pattern 4: MatMul + ReLU -> FusedMatMul(no bias, has_relu=true)
struct FuseMatMulRelu : OpRewritePattern<ReluOp> {
  FuseMatMulRelu(MLIRContext *ctx) : OpRewritePattern(ctx, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(ReluOp relu,
                                PatternRewriter &rewriter) const override {
    auto mm = relu.getInput().getDefiningOp<MatMulOp>();
    if (!mm || !mm.getResult().hasOneUse())
      return failure();

    auto fused = FusedMatMulOp::create(
        rewriter, relu.getLoc(), relu.getType(), mm.getLhs(), mm.getRhs(),
        Value(), rewriter.getBoolAttr(true));
    preserveOnnxName(relu, fused);
    rewriter.replaceOp(relu, fused.getResult());
    rewriter.eraseOp(mm);
    return success();
  }
};

// Pattern 5: Residual Add + ReLU -> FusedAddRelu
struct FuseAddRelu : OpRewritePattern<ReluOp> {
  FuseAddRelu(MLIRContext *ctx) : OpRewritePattern(ctx, /*benefit=*/1) {}

  LogicalResult matchAndRewrite(ReluOp relu,
                                PatternRewriter &rewriter) const override {
    auto add = relu.getInput().getDefiningOp<AddOp>();
    if (!add || !add.getResult().hasOneUse())
      return failure();

    auto fused = FusedAddReluOp::create(rewriter, relu.getLoc(), relu.getType(),
                                        add.getLhs(), add.getRhs());
    preserveOnnxName(relu, fused);
    rewriter.replaceOp(relu, fused.getResult());
    rewriter.eraseOp(add);
    return success();
  }
};

// Pattern 6: Conv2D(has_relu=false) + ReLU -> Conv2D(has_relu=true)
struct FuseConvRelu : OpRewritePattern<ReluOp> {
  FuseConvRelu(MLIRContext *ctx) : OpRewritePattern(ctx, /*benefit=*/3) {}

  LogicalResult matchAndRewrite(ReluOp relu,
                                PatternRewriter &rewriter) const override {
    auto conv = relu.getInput().getDefiningOp<Conv2DOp>();
    if (!conv || !conv.getResult().hasOneUse() || conv.getHasRelu())
      return failure();

    auto fused = Conv2DOp::create(
        rewriter, relu.getLoc(), relu.getType(), conv.getInput(),
        conv.getWeight(), conv.getBias(), conv.getStrideHAttr(),
        conv.getStrideWAttr(), conv.getPadHAttr(), conv.getPadWAttr(),
        rewriter.getBoolAttr(true));
    preserveOnnxName(relu, fused);
    rewriter.replaceOp(relu, fused.getResult());
    rewriter.eraseOp(conv);
    return success();
  }
};

struct TopFusionPass final
    : PassWrapper<TopFusionPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TopFusionPass)

  StringRef getArgument() const override { return "top-fuse"; }
  StringRef getDescription() const override {
    return "Fuse MatMul+Bias+ReLU, Conv2D+ReLU and Add+ReLU at Graph (Top) level";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FuseMatMulBiasRelu, FuseMatMulBias, FuseFusedMatMulRelu,
                 FuseMatMulRelu, FuseAddRelu, FuseConvRelu>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::top::createTopFusionPass() {
  return std::make_unique<TopFusionPass>();
}
