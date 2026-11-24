add_mlir_dialect_library(MLIRTopDialect
  TopDialect.cpp
  TopOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Top

  DEPENDS
  MLIRTopOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSideEffectInterfaces
)
