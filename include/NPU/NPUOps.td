#ifndef NPU_OPS_TD
#define NPU_OPS_TD

include "NPU/NPUDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def NPU_Tensor : StaticShapeTensorOf<[F32, I8]>;

//===----------------------------------------------------------------------===//
// High-Level NPU Compute Ops (TPU-MLIR `tpu` layer)
//===----------------------------------------------------------------------===//

def NPU_WeightOp : Op<NPU_Dialect, "weight", [Pure]> {
  let summary = "External weight tensor (FP32 or quantized INT8) stored in a binary file";
  let arguments = (ins
    I64Attr:$file_offset,
    I64Attr:$size_bytes
  );
  let results = (outs NPU_Tensor:$result);
}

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

def NPU_Conv2DOp : Op<NPU_Dialect, "conv2d", [Pure]> {
  let summary = "Hardware 4D NCHW Conv2D with optional bias/ReLU, quant scales & 4D tile config";
  let arguments = (ins
    NPU_Tensor:$input,
    NPU_Tensor:$weight,
    Optional<StaticShapeTensorOf<[F32]>>:$bias,
    DefaultValuedAttr<I64Attr, "1">:$stride_h,
    DefaultValuedAttr<I64Attr, "1">:$stride_w,
    DefaultValuedAttr<I64Attr, "0">:$pad_h,
    DefaultValuedAttr<I64Attr, "0">:$pad_w,
    DefaultValuedAttr<BoolAttr, "false">:$has_relu,
    DefaultValuedAttr<F32Attr, "1.0f">:$in_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$weight_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$out_scale,
    DefaultValuedAttr<I64Attr, "0">:$tile_h,
    DefaultValuedAttr<I64Attr, "0">:$tile_w,
    DefaultValuedAttr<I64Attr, "0">:$tile_co,
    DefaultValuedAttr<I64Attr, "0">:$tile_ci,
    DefaultValuedAttr<StrAttr, "\"none\"">:$reuse_mode
  );
  let results = (outs NPU_Tensor:$result);
  let hasVerifier = 1;
}

def NPU_MaxPool2DOp : Op<NPU_Dialect, "maxpool2d", [Pure]> {
  let summary = "Hardware 4D NCHW MaxPool2D with 3D tile config";
  let arguments = (ins
    NPU_Tensor:$input,
    DefaultValuedAttr<I64Attr, "2">:$kernel_h,
    DefaultValuedAttr<I64Attr, "2">:$kernel_w,
    DefaultValuedAttr<I64Attr, "2">:$stride_h,
    DefaultValuedAttr<I64Attr, "2">:$stride_w,
    DefaultValuedAttr<I64Attr, "0">:$pad_h,
    DefaultValuedAttr<I64Attr, "0">:$pad_w,
    DefaultValuedAttr<I64Attr, "0">:$tile_h,
    DefaultValuedAttr<I64Attr, "0">:$tile_w,
    DefaultValuedAttr<I64Attr, "0">:$tile_c
  );
  let results = (outs NPU_Tensor:$result);
  let hasVerifier = 1;
}

def NPU_AddOp : Op<NPU_Dialect, "add", [Pure]> {
  let summary = "Hardware element-wise add (2D/4D) or 1D bias add with optional ReLU";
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
  let summary = "Hardware element-wise ReLU (2D/4D)";
  let arguments = (ins
    NPU_Tensor:$input,
    DefaultValuedAttr<I64Attr, "0">:$tile_m,
    DefaultValuedAttr<I64Attr, "0">:$tile_n
  );
  let results = (outs NPU_Tensor:$result);
  let hasVerifier = 1;
}

def NPU_QuantizeOp : Op<NPU_Dialect, "quantize", [Pure]> {
  let summary = "Symmetric FP32 -> INT8 quantization (2D/4D)";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$input,
    F32Attr:$scale,
    DefaultValuedAttr<I64Attr, "0">:$tile_m,
    DefaultValuedAttr<I64Attr, "0">:$tile_n
  );
  let results = (outs StaticShapeTensorOf<[I8]>:$result);
}

def NPU_DequantizeOp : Op<NPU_Dialect, "dequantize", [Pure]> {
  let summary = "Symmetric INT8 -> FP32 dequantization (2D/4D)";
  let arguments = (ins
    StaticShapeTensorOf<[I8]>:$input,
    F32Attr:$scale,
    DefaultValuedAttr<I64Attr, "0">:$tile_m,
    DefaultValuedAttr<I64Attr, "0">:$tile_n
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
}

//===----------------------------------------------------------------------===//
// Low-Level NPU Command Ops (Real MLIR instructions)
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

//===----------------------------------------------------------------------===//
// 4D Vision Command Ops (Conv2D / MaxPool2D / 3D DMA with Hardware Padding & Halo Reuse)
//===----------------------------------------------------------------------===//

def NPU_DMALoad3DOp : NPU_CmdOp<"dma_load_3d"> {
  let summary = "3D NCHW sub-tensor DMA load with hardware zero-padding & optional on-chip Halo reuse";
  let arguments = (ins
    I64Attr:$tensor_id,
    I64Attr:$c_offset,
    I64Attr:$h_offset,
    I64Attr:$w_offset,
    I64Attr:$c_size,
    I64Attr:$h_size,
    I64Attr:$w_size,
    I64Attr:$src_h,
    I64Attr:$src_w,
    I64Attr:$sram_addr,
    I64Attr:$pad_top,
    I64Attr:$pad_bot,
    I64Attr:$pad_left,
    I64Attr:$pad_right,
    I64Attr:$dst_h,
    I64Attr:$dst_w,
    DefaultValuedAttr<I64Attr, "0">:$dst_h_offset,
    DefaultValuedAttr<I64Attr, "-1">:$halo_src_sram,
    DefaultValuedAttr<I64Attr, "0">:$halo_src_h,
    DefaultValuedAttr<I64Attr, "0">:$halo_rows,
    I64Attr:$elem_bytes,
    DefaultValuedAttr<StrAttr, "\"conv_in\"">:$role,
    DefaultValuedAttr<BoolAttr, "false">:$async_flag,
    DefaultValuedAttr<I64Attr, "-1">:$event_id
  );
}

def NPU_DMAStore3DOp : NPU_CmdOp<"dma_store_3d"> {
  let summary = "3D NCHW sub-tensor DMA store from SRAM to DRAM";
  let arguments = (ins
    I64Attr:$tensor_id,
    I64Attr:$c_offset,
    I64Attr:$h_offset,
    I64Attr:$w_offset,
    I64Attr:$c_size,
    I64Attr:$h_size,
    I64Attr:$w_size,
    I64Attr:$dst_h,
    I64Attr:$dst_w,
    I64Attr:$sram_addr,
    I64Attr:$elem_bytes,
    DefaultValuedAttr<BoolAttr, "false">:$async_flag,
    DefaultValuedAttr<I64Attr, "-1">:$event_id
  );
}

def NPU_Conv2DTileOp : NPU_CmdOp<"conv2d_tile"> {
  let summary = "Matrix unit 4D NCHW Conv2D tile multiply-accumulate with fused epilogue";
  let arguments = (ins
    I64Attr:$in_sram,
    I64Attr:$w_sram,
    I64Attr:$c_sram,
    I64Attr:$ci,
    I64Attr:$hi,
    I64Attr:$wi,
    I64Attr:$co,
    I64Attr:$ho,
    I64Attr:$wo,
    I64Attr:$kh,
    I64Attr:$kw,
    I64Attr:$sh,
    I64Attr:$sw,
    DefaultValuedAttr<BoolAttr, "false">:$is_int8,
    DefaultValuedAttr<F32Attr, "1.0f">:$in_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$w_scale,
    DefaultValuedAttr<F32Attr, "1.0f">:$out_scale,
    DefaultValuedAttr<I64Attr, "-1">:$bias_sram,
    DefaultValuedAttr<BoolAttr, "false">:$has_relu,
    DefaultValuedAttr<BoolAttr, "false">:$is_last_ci,
    DefaultValuedAttr<I64Attr, "0">:$out_sram,
    DefaultValuedAttr<BoolAttr, "false">:$out_is_int8
  );
}

def NPU_MaxPool2DTileOp : NPU_CmdOp<"maxpool2d_tile"> {
  let summary = "Vector unit 4D NCHW MaxPool2D tile op";
  let arguments = (ins
    I64Attr:$in_sram,
    I64Attr:$out_sram,
    I64Attr:$c,
    I64Attr:$hi,
    I64Attr:$wi,
    I64Attr:$ho,
    I64Attr:$wo,
    I64Attr:$kh,
    I64Attr:$kw,
    I64Attr:$sh,
    I64Attr:$sw,
    DefaultValuedAttr<BoolAttr, "false">:$is_int8
  );
}

#endif
