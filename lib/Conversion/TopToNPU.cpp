#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "Top/TopDialect.h"
#include "Top/TopOps.h"
#include "Top/TopPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace {

static void copyOnnxName(Operation *from, Operation *to) {
  if (auto name = from->getAttr("onnx.name"))
    to->setAttr("onnx.name", name);
}

struct LowerMatMul : OpConversionPattern<top::MatMulOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(top::MatMulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto res = npu::MatMulOp::create(
        rewriter, op.getLoc(), op.getType(), adaptor.getLhs(), adaptor.getRhs(),
        Value(), rewriter.getBoolAttr(false), rewriter.getF32FloatAttr(1.0f),
        rewriter.getF32FloatAttr(1.0f), rewriter.getF32FloatAttr(1.0f),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0), rewriter.getStringAttr("none"));
    copyOnnxName(op, res);
    rewriter.replaceOp(op, res.getResult());
    return success();
  }
};

struct LowerFusedMatMul : OpConversionPattern<top::FusedMatMulOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(top::FusedMatMulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto res = npu::MatMulOp::create(
        rewriter, op.getLoc(), op.getType(), adaptor.getLhs(), adaptor.getRhs(),
        adaptor.getBias(), op.getHasReluAttr(), rewriter.getF32FloatAttr(1.0f),
        rewriter.getF32FloatAttr(1.0f), rewriter.getF32FloatAttr(1.0f),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0), rewriter.getStringAttr("none"));
    copyOnnxName(op, res);
    rewriter.replaceOp(op, res.getResult());
    return success();
  }
};

struct LowerAdd : OpConversionPattern<top::AddOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(top::AddOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto res = npu::AddOp::create(
        rewriter, op.getLoc(), op.getType(), adaptor.getLhs(), adaptor.getRhs(),
        rewriter.getBoolAttr(false), rewriter.getF32FloatAttr(1.0f),
        rewriter.getF32FloatAttr(1.0f), rewriter.getF32FloatAttr(1.0f),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0));
    copyOnnxName(op, res);
    rewriter.replaceOp(op, res.getResult());
    return success();
  }
};

struct LowerFusedAddRelu : OpConversionPattern<top::FusedAddReluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(top::FusedAddReluOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto res = npu::AddOp::create(
        rewriter, op.getLoc(), op.getType(), adaptor.getLhs(), adaptor.getRhs(),
        rewriter.getBoolAttr(true), rewriter.getF32FloatAttr(1.0f),
        rewriter.getF32FloatAttr(1.0f), rewriter.getF32FloatAttr(1.0f),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0));
    copyOnnxName(op, res);
    rewriter.replaceOp(op, res.getResult());
    return success();
  }
};

struct LowerRelu : OpConversionPattern<top::ReluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(top::ReluOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto res = npu::ReluOp::create(
        rewriter, op.getLoc(), op.getType(), adaptor.getInput(),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0));
    copyOnnxName(op, res);
    rewriter.replaceOp(op, res.getResult());
    return success();
  }
};

struct LowerWeight : OpConversionPattern<top::WeightOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(top::WeightOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto res = npu::WeightOp::create(rewriter, op.getLoc(), op.getType(),
                                     op.getFileOffsetAttr(),
                                     op.getSizeBytesAttr());
    copyOnnxName(op, res);
    rewriter.replaceOp(op, res.getResult());
    return success();
  }
};

struct LowerConv2D : OpConversionPattern<top::Conv2DOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(top::Conv2DOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto res = npu::Conv2DOp::create(
        rewriter, op.getLoc(), op.getType(), adaptor.getInput(),
        adaptor.getWeight(), adaptor.getBias(), op.getStrideHAttr(),
        op.getStrideWAttr(), op.getPadHAttr(), op.getPadWAttr(),
        op.getHasReluAttr(), rewriter.getF32FloatAttr(1.0f),
        rewriter.getF32FloatAttr(1.0f), rewriter.getF32FloatAttr(1.0f),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0),
        rewriter.getStringAttr("none"));
    copyOnnxName(op, res);
    rewriter.replaceOp(op, res.getResult());
    return success();
  }
};

struct LowerMaxPool2D : OpConversionPattern<top::MaxPool2DOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(top::MaxPool2DOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto res = npu::MaxPool2DOp::create(
        rewriter, op.getLoc(), op.getType(), adaptor.getInput(),
        op.getKernelHAttr(), op.getKernelWAttr(), op.getStrideHAttr(),
        op.getStrideWAttr(), op.getPadHAttr(), op.getPadWAttr(),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0));
    copyOnnxName(op, res);
    rewriter.replaceOp(op, res.getResult());
    return success();
  }
};

struct TopToNPUPass final
    : PassWrapper<TopToNPUPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TopToNPUPass)

  StringRef getArgument() const override { return "top-to-npu"; }
  StringRef getDescription() const override {
    return "Lower Top graph dialect to hardware-aware NPU compute dialect";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<npu::NPUDialect>();
  }

  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.addLegalDialect<npu::NPUDialect, arith::ArithDialect,
                           func::FuncDialect>();
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<top::TopDialect>();

    RewritePatternSet patterns(&getContext());
    patterns.add<LowerMatMul, LowerFusedMatMul, LowerAdd, LowerFusedAddRelu,
                 LowerRelu, LowerWeight, LowerConv2D, LowerMaxPool2D>(
        &getContext());
    if (failed(applyFullConversion(getOperation(), target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // Propagate external weights file attribute from top -> npu.
    getOperation().walk([](func::FuncOp f) {
      if (auto wf = f->getAttr("top.weights_file")) {
        f->setAttr("npu.weights_file", wf);
        f->removeAttr("top.weights_file");
      }
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::top::createTopToNPUPass() {
  return std::make_unique<TopToNPUPass>();
}

void mlir::top::registerTopPasses() {
  mlir::registerPass([]() -> std::unique_ptr<Pass> {
    return createTopFusionPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<Pass> {
    return createTopToNPUPass();
  });
}
