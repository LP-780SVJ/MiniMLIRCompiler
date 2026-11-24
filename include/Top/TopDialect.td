#ifndef TOP_DIALECT_TD
#define TOP_DIALECT_TD

include "mlir/IR/OpBase.td"

def Top_Dialect : Dialect {
  let name = "top";
  let summary = "Hardware-independent neural network graph dialect (TPU-MLIR style)";
  let cppNamespace = "::mlir::top";
}

#endif
