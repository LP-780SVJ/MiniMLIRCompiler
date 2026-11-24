add_mlir_library(MLIRTopTransforms
  TopFusion.cpp

  LINK_LIBS PUBLIC
  MLIRTopDialect
  MLIRFuncDialect
  MLIRPass
  MLIRTransformUtils
)
