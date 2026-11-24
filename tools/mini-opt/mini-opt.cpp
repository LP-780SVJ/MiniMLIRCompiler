#include "NPU/NPUDialect.h"
#include "NPU/NPUPasses.h"
#include "Top/TopDialect.h"
#include "Top/TopPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::top::registerTopPasses();
  mlir::npu::registerNPUPasses();
  mlir::registerTransformsPasses();

  mlir::DialectRegistry registry;
  registry.insert<mlir::top::TopDialect, mlir::npu::NPUDialect,
                  mlir::arith::ArithDialect, mlir::func::FuncDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "MiniNPUCompiler optimizer\n", registry));
}
