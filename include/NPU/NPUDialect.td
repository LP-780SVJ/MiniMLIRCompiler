#ifndef NPU_DIALECT_TD
#define NPU_DIALECT_TD

include "mlir/IR/OpBase.td"

def NPU_Dialect : Dialect {
  let name = "npu";
  let summary = "Hardware-aware NPU compute and command dialect";
  let cppNamespace = "::mlir::npu";
}

#endif
