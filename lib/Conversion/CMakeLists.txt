add_mlir_library(MLIRTopToNPU
  TopToNPU.cpp

  LINK_LIBS PUBLIC
  MLIRTopDialect
  MLIRNPUDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
)
