#ifndef NPU_OPS_TD
#define NPU_OPS_TD

include "NPU/NPUDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def NPU_Tensor : StaticShapeTensorOf<[F32, I8]>;

//===----------------------------------------------------------------------===//
// High-Level NPU Compute Ops (TPU-MLIR `tpu` layer)
//===----------------------------------------------------------------------===//

def NPU_MatMulOp : Op<NPU_Dialect, "matmul", [Pure]> {
  let summary = "Hardware MatMul with optional bias/ReLU epilogue, quant scales & tile config";
  let arguments = (ins
    NPU_Tensor:$lhs,
    NPU_Tensor:$rhs,
    Optional<StaticShapeTensorOf<[F32]>>:$bias,
    DefaultValuedAttr<BoolAttr, "false">:$has_relu,
    DefaultValuedAttr<F32Attr, "1.0f">:$lhs_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$rhs_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$out_scale,
    DefaultValuedAttr<I64Attr, "0">:$tile_m,
    DefaultValuedAttr<I64Attr, "0">:$tile_n,
    DefaultValuedAttr<I64Attr, "0">:$tile_k,
    DefaultValuedAttr<StrAttr, "\"none\"">:$reuse_mode
  );
  let results = (outs NPU_Tensor:$result);
  let hasVerifier = 1;
}

def NPU_AddOp : Op<NPU_Dialect, "add", [Pure]> {
  let summary = "Hardware element-wise add or 1D bias add with optional ReLU";
  let arguments = (ins
    NPU_Tensor:$lhs,
    NPU_Tensor:$rhs,
    DefaultValuedAttr<BoolAttr, "false">:$has_relu,
    DefaultValuedAttr<F32Attr, "1.0f">:$lhs_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$rhs_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$out_scale,
    DefaultValuedAttr<I64Attr, "0">:$tile_m,
    DefaultValuedAttr<I64Attr, "0">:$tile_n
  );
  let results = (outs NPU_Tensor:$result);
  let hasVerifier = 1;
}

def NPU_ReluOp : Op<NPU_Dialect, "relu", [Pure]> {
  let summary = "Hardware element-wise ReLU";
  let arguments = (ins
    NPU_Tensor:$input,
    DefaultValuedAttr<I64Attr, "0">:$tile_m,
    DefaultValuedAttr<I64Attr, "0">:$tile_n
  );
  let results = (outs NPU_Tensor:$result);
  let hasVerifier = 1;
}

def NPU_QuantizeOp : Op<NPU_Dialect, "quantize", [Pure]> {
  let summary = "Symmetric FP32 -> INT8 quantization";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$input,
    F32Attr:$scale,
    DefaultValuedAttr<I64Attr, "0">:$tile_m,
    DefaultValuedAttr<I64Attr, "0">:$tile_n
  );
  let results = (outs StaticShapeTensorOf<[I8]>:$result);
}

def NPU_DequantizeOp : Op<NPU_Dialect, "dequantize", [Pure]> {
  let summary = "Symmetric INT8 -> FP32 dequantization";
  let arguments = (ins
    StaticShapeTensorOf<[I8]>:$input,
    F32Attr:$scale,
    DefaultValuedAttr<I64Attr, "0">:$tile_m,
    DefaultValuedAttr<I64Attr, "0">:$tile_n
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
}

//===----------------------------------------------------------------------===//
// Low-Level NPU Command Ops (Real MLIR instructions replacing giant Attrs)
//===----------------------------------------------------------------------===//

class NPU_CmdOp<string mnemonic>
    : Op<NPU_Dialect, mnemonic, [MemoryEffects<[MemRead, MemWrite]>]>;

def NPU_ZeroOp : NPU_CmdOp<"zero"> {
  let summary = "Zero-initialize an SRAM accumulator region";
  let arguments = (ins
    I64Attr:$sram_addr,
    I64Attr:$rows,
    I64Attr:$cols,
    I64Attr:$elem_bytes
  );
}

def NPU_DMALoadOp : NPU_CmdOp<"dma_load"> {
  let summary = "2D strided DMA load from DRAM to SRAM (sync or async)";
  let arguments = (ins
    I64Attr:$tensor_id,
    I64Attr:$dram_offset,
    I64Attr:$sram_addr,
    I64Attr:$rows,
    I64Attr:$cols,
    I64Attr:$src_stride_bytes,
    I64Attr:$elem_bytes,
    DefaultValuedAttr<BoolAttr, "false">:$async_flag,
    DefaultValuedAttr<I64Attr, "-1">:$event_id
  );
}

def NPU_DMAStoreOp : NPU_CmdOp<"dma_store"> {
  let summary = "2D strided DMA store from SRAM to DRAM";
  let arguments = (ins
    I64Attr:$tensor_id,
    I64Attr:$dram_offset,
    I64Attr:$sram_addr,
    I64Attr:$rows,
    I64Attr:$cols,
    I64Attr:$dst_stride_bytes,
    I64Attr:$elem_bytes,
    DefaultValuedAttr<BoolAttr, "false">:$async_flag,
    DefaultValuedAttr<I64Attr, "-1">:$event_id
  );
}

def NPU_MatMulTileOp : NPU_CmdOp<"matmul_tile"> {
  let summary = "Matrix unit tile multiply-accumulate with optional fused epilogue";
  let arguments = (ins
    I64Attr:$a_sram,
    I64Attr:$b_sram,
    I64Attr:$c_sram,
    I64Attr:$m,
    I64Attr:$n,
    I64Attr:$k,
    DefaultValuedAttr<BoolAttr, "false">:$is_int8,
    DefaultValuedAttr<F32Attr, "1.0f">:$a_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$b_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$out_scale,
    DefaultValuedAttr<I64Attr, "-1">:$bias_sram,
    DefaultValuedAttr<BoolAttr, "false">:$has_relu,
    DefaultValuedAttr<BoolAttr, "false">:$is_last_k,
    DefaultValuedAttr<I64Attr, "0">:$out_sram,
    DefaultValuedAttr<BoolAttr, "false">:$out_is_int8
  );
}

def NPU_VecOp : NPU_CmdOp<"vec_op"> {
  let summary = "Vector unit tile op (add / relu / quantize / dequantize)";
  let arguments = (ins
    StrAttr:$op_kind,
    I64Attr:$a_sram,
    DefaultValuedAttr<I64Attr, "-1">:$b_sram,
    I64Attr:$out_sram,
    I64Attr:$rows,
    I64Attr:$cols,
    DefaultValuedAttr<BoolAttr, "false">:$is_bias_1d,
    DefaultValuedAttr<BoolAttr, "false">:$has_relu,
    DefaultValuedAttr<BoolAttr, "false">:$is_int8,
    DefaultValuedAttr<F32Attr, "1.0f">:$a_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$b_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$out_scale
  );
}

def NPU_WaitOp : NPU_CmdOp<"wait"> {
  let summary = "Synchronize compute/DMA engine with an async event ID";
  let arguments = (ins I64Attr:$event_id);
}

#endif
