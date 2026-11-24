#ifndef TOP_OPS_TD
#define TOP_OPS_TD

include "Top/TopDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class Top_Op<string mnemonic, list<Trait> traits = [Pure]>
    : Op<Top_Dialect, mnemonic, traits>;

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
  let summary = "Element-wise add [M,N]+[M,N] or 1D bias broadcast [M,N]+[N]";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$lhs,
    StaticShapeTensorOf<[F32]>:$rhs
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

def Top_ReluOp : Top_Op<"relu"> {
  let summary = "Element-wise ReLU max(x, 0)";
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
  let summary = "Fused element-wise Add + ReLU (e.g. residual skip + ReLU)";
  let arguments = (ins
    StaticShapeTensorOf<[F32]>:$lhs,
    StaticShapeTensorOf<[F32]>:$rhs
  );
  let results = (outs StaticShapeTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}

#endif
