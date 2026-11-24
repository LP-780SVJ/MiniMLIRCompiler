module {
  func.func @bad_matmul(%a: tensor<16x32xf32>, %b: tensor<64x16xf32>) -> tensor<16x16xf32> {
    // expected-error @below {{matmul shape mismatch}}
    %0 = "top.matmul"(%a, %b) : (tensor<16x32xf32>, tensor<64x16xf32>) -> tensor<16x16xf32>
    return %0 : tensor<16x16xf32>
  }
}
