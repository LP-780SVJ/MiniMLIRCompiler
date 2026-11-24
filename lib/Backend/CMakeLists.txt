add_mlir_library(MLIRNPUBackend
  NPUQuantize.cpp
  NPUTiling.cpp
  NPULowerToCmd.cpp

  LINK_LIBS PUBLIC
  MLIRNPUDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  LLVMSupport
)
