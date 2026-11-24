module {
  func.func @test_fusion(%x: tensor<64x128xf32>, %w1: tensor<128x64xf32>, %b1: tensor<64xf32>,
                         %w2: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64x64xf32>) {
    // 1. Single-use chain: MatMul + Bias + ReLU -> should fuse into top.fused_matmul(has_relu=true)
    %mm1 = "top.matmul"(%x, %w1) {onnx.name = "mm1"} : (tensor<64x128xf32>, tensor<128x64xf32>) -> tensor<64x64xf32>
    %add1 = "top.add"(%mm1, %b1) {onnx.name = "add1"} : (tensor<64x64xf32>, tensor<64xf32>) -> tensor<64x64xf32>
    %relu1 = "top.relu"(%add1) {onnx.name = "relu1"} : (tensor<64x64xf32>) -> tensor<64x64xf32>

    // 2. Multi-use MatMul: returned AND passed to ReLU -> must NOT fuse!
    %mm2 = "top.matmul"(%relu1, %w2) {onnx.name = "mm2"} : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %relu2 = "top.relu"(%mm2) {onnx.name = "relu2"} : (tensor<64x64xf32>) -> tensor<64x64xf32>

    // 3. Residual Add + ReLU -> should fuse into top.fused_add_relu
    %res = "top.add"(%relu2, %relu1) : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %out = "top.relu"(%res) {onnx.name = "out"} : (tensor<64x64xf32>) -> tensor<64x64xf32>
    return %out, %mm2 : tensor<64x64xf32>, tensor<64x64xf32>
  }
}
