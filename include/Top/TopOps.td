#ifndef TOP_OPS_TD
#define TOP_OPS_TD

include "Top/TopDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class Top_Op<string mnemonic, list<Trait> traits = [Pure]>
    : Op<Top_Dialect, mnemonic, traits>;

def Top_WeightOp : Top_Op<"weight"> {
  let summary = "External FP32 weight tensor stored in an external binary file";
  let arguments = (ins
    I64Attr:$file_offset,
    I64Attr:$size_bytes
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
}

def Top_MatMulOp : Top_Op<"matmul"> {
  let summary = "2D FP32 matrix multiplication [M,K] x [K,N] -> [M,N]";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$lhs,
    StaticShapeTensorOf<[F32]>:$rhs
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

def Top_AddOp : Top_Op<"add"> {
  let summary = "Element-wise add (2D/4D) or 1D bias broadcast [M,N]+[N]";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$lhs,
    StaticShapeTensorOf<[F32]>:$rhs
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

def Top_ReluOp : Top_Op<"relu"> {
  let summary = "Element-wise ReLU max(x, 0) (2D/4D)";
  let arguments = (ins StaticShapeTensorOf<[F32]>:$input);
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

def Top_FusedMatMulOp : Top_Op<"fused_matmul"> {
  let summary = "Fused MatMul + optional 1D Bias + optional ReLU";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$lhs,
    StaticShapeTensorOf<[F32]>:$rhs,
    Optional<StaticShapeTensorOf<[F32]>>:$bias,
    DefaultValuedAttr<BoolAttr, "false">:$has_relu
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

def Top_FusedAddReluOp : Top_Op<"fused_add_relu"> {
  let summary = "Fused element-wise Add + ReLU (2D/4D residual skip + ReLU)";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$lhs,
    StaticShapeTensorOf<[F32]>:$rhs
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

def Top_Conv2DOp : Top_Op<"conv2d"> {
  let summary = "4D NCHW FP32 Conv2D with optional 1D bias and optional ReLU";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$input,
    StaticShapeTensorOf<[F32]>:$weight,
    Optional<StaticShapeTensorOf<[F32]>>:$bias,
    DefaultValuedAttr<I64Attr, "1">:$stride_h,
    DefaultValuedAttr<I64Attr, "1">:$stride_w,
    DefaultValuedAttr<I64Attr, "0">:$pad_h,
    DefaultValuedAttr<I64Attr, "0">:$pad_w,
    DefaultValuedAttr<BoolAttr, "false">:$has_relu
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

def Top_MaxPool2DOp : Top_Op<"maxpool2d"> {
  let summary = "4D NCHW FP32 MaxPool2D";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$input,
    DefaultValuedAttr<I64Attr, "2">:$kernel_h,
    DefaultValuedAttr<I64Attr, "2">:$kernel_w,
    DefaultValuedAttr<I64Attr, "2">:$stride_h,
    DefaultValuedAttr<I64Attr, "2">:$stride_w,
    DefaultValuedAttr<I64Attr, "0">:$pad_h,
    DefaultValuedAttr<I64Attr, "0">:$pad_w
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

#endif
