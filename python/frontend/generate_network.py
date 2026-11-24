"""Generate a realistic 5-layer Residual MLP ONNX network (DeepResMLP) for benchmarking."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_deep_res_mlp(out_model: Path, out_inputs: Path, batch: int = 64, seed: int = 42):
    """Build DeepResMLP (15 ONNX nodes, 5 linear layers + 1 residual skip):
      X[B,128] -> FC1(128->512)+Bias+ReLU -> FC2(512->256)+Bias+ReLU
               -> FC3(256->256)+Bias+ReLU -> FC4(256->128)+Bias
               -> ResAdd(X)+ReLU -> Head(128->64)+Bias -> Y[B,64]
    """
    rng = np.random.default_rng(seed)

    def he_weight(in_dim: int, out_dim: int) -> np.ndarray:
        return rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, out_dim)).astype(np.float32)

    def bias(out_dim: int) -> np.ndarray:
        return rng.normal(0.0, 0.05, size=(out_dim,)).astype(np.float32)

    weights = {
        "W1": he_weight(128, 512), "b1": bias(512),
        "W2": he_weight(512, 256), "b2": bias(256),
        "W3": he_weight(256, 256), "b3": bias(256),
        "W4": he_weight(256, 128), "b4": bias(128),
        "W5": he_weight(128, 64),  "b5": bias(64),
    }

    initializers = [numpy_helper.from_array(arr, name=name) for name, arr in weights.items()]
    nodes = [
        # Layer 1: 128 -> 512 + bias + ReLU
        helper.make_node("MatMul", ["X", "W1"], ["fc1_mm"], name="fc1_mm"),
        helper.make_node("Add", ["fc1_mm", "b1"], ["fc1_add"], name="fc1_add"),
        helper.make_node("Relu", ["fc1_add"], ["fc1_out"], name="fc1_relu"),
        # Layer 2: 512 -> 256 + bias + ReLU
        helper.make_node("MatMul", ["fc1_out", "W2"], ["fc2_mm"], name="fc2_mm"),
        helper.make_node("Add", ["fc2_mm", "b2"], ["fc2_add"], name="fc2_add"),
        helper.make_node("Relu", ["fc2_add"], ["fc2_out"], name="fc2_relu"),
        # Layer 3: 256 -> 256 + bias + ReLU
        helper.make_node("MatMul", ["fc2_out", "W3"], ["fc3_mm"], name="fc3_mm"),
        helper.make_node("Add", ["fc3_mm", "b3"], ["fc3_add"], name="fc3_add"),
        helper.make_node("Relu", ["fc3_add"], ["fc3_out"], name="fc3_relu"),
        # Layer 4: 256 -> 128 + bias (no ReLU before residual add)
        helper.make_node("MatMul", ["fc3_out", "W4"], ["fc4_mm"], name="fc4_mm"),
        helper.make_node("Add", ["fc4_mm", "b4"], ["fc4_out"], name="fc4_add"),
        # Residual skip connection: Add(fc4_out, X) + ReLU
        helper.make_node("Add", ["fc4_out", "X"], ["res_add"], name="res_add"),
        helper.make_node("Relu", ["res_add"], ["res_out"], name="res_relu"),
        # Classification head: 128 -> 64 + bias
        helper.make_node("MatMul", ["res_out", "W5"], ["head_mm"], name="head_mm"),
        helper.make_node("Add", ["head_mm", "b5"], ["Y"], name="head_add"),
    ]

    graph = helper.make_graph(
        nodes,
        "DeepResMLP",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [batch, 128])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [batch, 64])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)

    out_model.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_model)

    x_data = rng.normal(0.0, 1.0, size=(batch, 128)).astype(np.float32)
    out_inputs.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_inputs, X=x_data)


def main():
    parser = argparse.ArgumentParser(description="Generate DeepResMLP ONNX benchmark model")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    build_deep_res_mlp(args.model, args.inputs, batch=args.batch)


if __name__ == "__main__":
    main()
