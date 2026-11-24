add_mlir_dialect_library(MLIRNPUDialect
  NPUDialect.cpp
  NPUOps.cpp
  HardwareConfig.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/NPU

  DEPENDS
  MLIRNPUOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSideEffectInterfaces
  LLVMSupport
)
