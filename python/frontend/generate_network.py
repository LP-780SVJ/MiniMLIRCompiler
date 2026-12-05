"""Generate realistic ONNX benchmark networks:
  - DeepResMLP (2D MatMul + Residual)
  - MiniMobileNet (2D Pointwise Inverted Residual, 16x SRAM overflow)
  - MiniConvNet (4D Conv2D 5x5/3x3/1x1 + MaxPool + Residual + Odd Tails)
  - VGG-11 Features (Official TorchVision 8-Conv + 5-MaxPool backbone, 98x SRAM overflow)
"""

import argparse
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_deep_res_mlp(out_model: Path, out_inputs: Path, batch: int = 64, seed: int = 42):
    """Build DeepResMLP (15 ONNX nodes, 5 linear layers + 1 residual skip)."""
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
        helper.make_node("MatMul", ["X", "W1"], ["fc1_mm"], name="fc1_mm"),
        helper.make_node("Add", ["fc1_mm", "b1"], ["fc1_add"], name="fc1_add"),
        helper.make_node("Relu", ["fc1_add"], ["fc1_out"], name="fc1_relu"),
        helper.make_node("MatMul", ["fc1_out", "W2"], ["fc2_mm"], name="fc2_mm"),
        helper.make_node("Add", ["fc2_mm", "b2"], ["fc2_add"], name="fc2_add"),
        helper.make_node("Relu", ["fc2_add"], ["fc2_out"], name="fc2_relu"),
        helper.make_node("MatMul", ["fc2_out", "W3"], ["fc3_mm"], name="fc3_mm"),
        helper.make_node("Add", ["fc3_mm", "b3"], ["fc3_add"], name="fc3_add"),
        helper.make_node("Relu", ["fc3_add"], ["fc3_out"], name="fc3_relu"),
        helper.make_node("MatMul", ["fc3_out", "W4"], ["fc4_mm"], name="fc4_mm"),
        helper.make_node("Add", ["fc4_mm", "b4"], ["fc4_out"], name="fc4_add"),
        helper.make_node("Add", ["fc4_out", "X"], ["res_add"], name="res_add"),
        helper.make_node("Relu", ["res_add"], ["res_out"], name="res_relu"),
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


def build_mini_mobilenet(out_model: Path, out_inputs: Path, spatial: int = 1024, seed: int = 42):
    """Build MiniMobileNet (MobileNetV2-style Inverted Residual Pointwise backbone, 21 ONNX nodes)."""
    rng = np.random.default_rng(seed)

    def he_weight(in_dim: int, out_dim: int, scale: float = 1.0) -> np.ndarray:
        return rng.normal(0.0, scale * np.sqrt(2.0 / in_dim), size=(in_dim, out_dim)).astype(np.float32)

    def bias(out_dim: int) -> np.ndarray:
        return rng.normal(0.0, 0.05, size=(out_dim,)).astype(np.float32)

    weights = {
        "W_b1_exp":  he_weight(64, 256),         "b_b1_exp":  bias(256),
        "W_b1_proj": he_weight(256, 64, 0.5),    "b_b1_proj": bias(64),
        "W_b2_exp":  he_weight(64, 512),         "b_b2_exp":  bias(512),
        "W_b2_proj": he_weight(512, 128),        "b_b2_proj": bias(128),
        "W_b3_exp":  he_weight(128, 512),        "b_b3_exp":  bias(512),
        "W_b3_proj": he_weight(512, 128, 0.5),   "b_b3_proj": bias(128),
        "W_head":    he_weight(128, 64),         "b_head":    bias(64),
    }

    initializers = [numpy_helper.from_array(arr, name=name) for name, arr in weights.items()]
    nodes = [
        helper.make_node("MatMul", ["X", "W_b1_exp"], ["b1_exp_mm"], name="b1_exp_mm"),
        helper.make_node("Add", ["b1_exp_mm", "b_b1_exp"], ["b1_exp_add"], name="b1_exp_add"),
        helper.make_node("Relu", ["b1_exp_add"], ["b1_exp_out"], name="b1_exp_relu"),
        helper.make_node("MatMul", ["b1_exp_out", "W_b1_proj"], ["b1_proj_mm"], name="b1_proj_mm"),
        helper.make_node("Add", ["b1_proj_mm", "b_b1_proj"], ["b1_proj_out"], name="b1_proj_add"),
        helper.make_node("Add", ["b1_proj_out", "X"], ["b1_res_add"], name="b1_res_add"),
        helper.make_node("Relu", ["b1_res_add"], ["b1_out"], name="b1_res_relu"),

        helper.make_node("MatMul", ["b1_out", "W_b2_exp"], ["b2_exp_mm"], name="b2_exp_mm"),
        helper.make_node("Add", ["b2_exp_mm", "b_b2_exp"], ["b2_exp_add"], name="b2_exp_add"),
        helper.make_node("Relu", ["b2_exp_add"], ["b2_exp_out"], name="b2_exp_relu"),
        helper.make_node("MatMul", ["b2_exp_out", "W_b2_proj"], ["b2_proj_mm"], name="b2_proj_mm"),
        helper.make_node("Add", ["b2_proj_mm", "b_b2_proj"], ["b2_proj_add"], name="b2_proj_add"),
        helper.make_node("Relu", ["b2_proj_add"], ["b2_out"], name="b2_proj_relu"),

        helper.make_node("MatMul", ["b2_out", "W_b3_exp"], ["b3_exp_mm"], name="b3_exp_mm"),
        helper.make_node("Add", ["b3_exp_mm", "b_b3_exp"], ["b3_exp_add"], name="b3_exp_add"),
        helper.make_node("Relu", ["b3_exp_add"], ["b3_exp_out"], name="b3_exp_relu"),
        helper.make_node("MatMul", ["b3_exp_out", "W_b3_proj"], ["b3_proj_mm"], name="b3_proj_mm"),
        helper.make_node("Add", ["b3_proj_mm", "b_b3_proj"], ["b3_proj_out"], name="b3_proj_add"),
        helper.make_node("Add", ["b3_proj_out", "b2_out"], ["b3_res_add"], name="b3_res_add"),
        helper.make_node("Relu", ["b3_res_add"], ["b3_out"], name="b3_res_relu"),

        helper.make_node("MatMul", ["b3_out", "W_head"], ["head_mm"], name="head_mm"),
        helper.make_node("Add", ["head_mm", "b_head"], ["Y"], name="head_add"),
    ]

    graph = helper.make_graph(
        nodes,
        "MiniMobileNet",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [spatial, 64])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [spatial, 64])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)

    out_model.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_model)

    side = int(math.isqrt(spatial))
    coords = np.linspace(-1.0, 1.0, spatial, dtype=np.float32)[:, None]
    if side * side == spatial:
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, side, dtype=np.float32),
            np.linspace(-1.0, 1.0, side, dtype=np.float32),
            indexing="ij",
        )
        spatial_basis = np.stack([xx.ravel(), yy.ravel(), (xx * yy).ravel()], axis=1)
        proj = rng.normal(0.0, 0.5, size=(3, 64)).astype(np.float32)
        x_data = (spatial_basis @ proj + rng.normal(0.0, 0.85, size=(spatial, 64))).astype(np.float32)
    else:
        proj = rng.normal(0.0, 0.5, size=(1, 64)).astype(np.float32)
        x_data = (coords @ proj + rng.normal(0.0, 0.85, size=(spatial, 64))).astype(np.float32)

    out_inputs.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_inputs, X=x_data)


def _synth_rgb_image(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, height, dtype=np.float32),
        np.linspace(-1.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    r = 0.7 * np.sin(3.0 * xx) + 0.5 * yy
    g = 0.7 * np.cos(3.0 * yy) - 0.4 * xx
    b = 0.6 * np.exp(-2.0 * (xx * xx + yy * yy))
    img = np.stack([r, g, b], axis=0)[None, :, :, :]
    img = img + rng.normal(0.0, 0.25, size=img.shape).astype(np.float32)
    return img.astype(np.float32)


def build_mini_convnet(out_model: Path, out_inputs: Path, seed: int = 42):
    """Build MiniConvNet (1x3x68x68, non-pow2 tails 68->34->17->9, covering all Overlap regimes):
      - stem:    Conv 5x5 (3->32, s=2, p=2) + ReLU    -> [1,32,34,34] (overlap=3)
      - conv2:   Conv 3x3 (32->64, s=1, p=1) + ReLU   -> [1,64,34,34] (overlap=2, 290 KiB > SRAM)
      - pool1:   MaxPool 2x2 (s=2)                    -> [1,64,17,17] (overlap=0, odd 17x17)
      - res_1x1: Conv 1x1 (64->32) + ReLU             -> [1,32,17,17] (overlap=0)
      - res_3x3: Conv 3x3 (32->64, s=1, p=1)          -> [1,64,17,17] (overlap=2)
      - res_add: Add(pool1, res_3x3) + ReLU           -> [1,64,17,17] (4D Residual Add+ReLU)
      - down_s2: Conv 3x3 (64->64, s=2, p=1) + ReLU   -> [1,64,9,9]   (overlap=1, odd 9x9)
      - head:    Conv 1x1 (64->16)                    -> [1,16,9,9]
    """
    rng = np.random.default_rng(seed)

    def conv_w(co: int, ci: int, kh: int, kw: int, scale: float = 1.0) -> np.ndarray:
        fan_in = ci * kh * kw
        return rng.normal(0.0, scale * np.sqrt(2.0 / fan_in), size=(co, ci, kh, kw)).astype(np.float32)

    def bias(co: int) -> np.ndarray:
        return rng.normal(0.0, 0.05, size=(co,)).astype(np.float32)

    weights = {
        "W_stem":  conv_w(32, 3, 5, 5),       "b_stem":  bias(32),
        "W_conv2": conv_w(64, 32, 3, 3),      "b_conv2": bias(64),
        "W_r1":    conv_w(32, 64, 1, 1),      "b_r1":    bias(32),
        "W_r2":    conv_w(64, 32, 3, 3, 0.6), "b_r2":    bias(64),
        "W_down":  conv_w(64, 64, 3, 3),      "b_down":  bias(64),
        "W_head":  conv_w(16, 64, 1, 1),      "b_head":  bias(16),
    }

    initializers = [numpy_helper.from_array(arr, name=name) for name, arr in weights.items()]
    nodes = [
        helper.make_node("Conv", ["X", "W_stem", "b_stem"], ["stem_c"], strides=[2, 2], pads=[2, 2, 2, 2], name="stem_c"),
        helper.make_node("Relu", ["stem_c"], ["stem_out"], name="stem_relu"),

        helper.make_node("Conv", ["stem_out", "W_conv2", "b_conv2"], ["c2_c"], strides=[1, 1], pads=[1, 1, 1, 1], name="c2_c"),
        helper.make_node("Relu", ["c2_c"], ["c2_out"], name="c2_relu"),

        helper.make_node("MaxPool", ["c2_out"], ["pool1_out"], kernel_shape=[2, 2], strides=[2, 2], name="pool1"),

        helper.make_node("Conv", ["pool1_out", "W_r1", "b_r1"], ["r1_c"], strides=[1, 1], pads=[0, 0, 0, 0], name="r1_c"),
        helper.make_node("Relu", ["r1_c"], ["r1_out"], name="r1_relu"),
        helper.make_node("Conv", ["r1_out", "W_r2", "b_r2"], ["r2_out"], strides=[1, 1], pads=[1, 1, 1, 1], name="r2_c"),
        helper.make_node("Add", ["pool1_out", "r2_out"], ["res_add"], name="res_add"),
        helper.make_node("Relu", ["res_add"], ["res_out"], name="res_relu"),

        helper.make_node("Conv", ["res_out", "W_down", "b_down"], ["down_c"], strides=[2, 2], pads=[1, 1, 1, 1], name="down_c"),
        helper.make_node("Relu", ["down_c"], ["down_out"], name="down_relu"),

        helper.make_node("Conv", ["down_out", "W_head", "b_head"], ["Y"], strides=[1, 1], pads=[0, 0, 0, 0], name="head_c"),
    ]

    graph = helper.make_graph(
        nodes,
        "MiniConvNet",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 68, 68])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16, 9, 9])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)

    out_model.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_model)

    x_data = _synth_rgb_image(rng, 68, 68)
    out_inputs.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_inputs, X=x_data)


def build_vgg11_features(out_model: Path, out_inputs: Path, seed: int = 42, weights_mode: str = "random"):
    """Build official TorchVision VGG-11 features backbone:
      [1, 3, 224, 224] -> 8x Conv3x3(s=1,p=1)+ReLU + 5x MaxPool2x2(s=2) -> [1, 512, 7, 7]
      Peak feature map: Conv1 out [1, 64, 224, 224] = 12.25 MiB (98x of 128 KiB SRAM).
    """
    rng = np.random.default_rng(seed)

    # Exact TorchVision VGG-11 'A' cfg: [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']
    vgg11_cfg = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]

    pretrained_convs = None
    if weights_mode == "pretrained":
        try:
            import torchvision.models as tv_models
            import torch.nn as nn

            vgg = tv_models.vgg11(weights=tv_models.VGG11_Weights.DEFAULT)
            pretrained_convs = [m for m in vgg.features if isinstance(m, nn.Conv2d)]
        except Exception as e:
            print(f"[warn] torchvision pretrained weights unavailable ({e}); falling back to deterministic He weights.")

    initializers = []
    nodes = []
    cur = "X"
    in_c = 3
    conv_idx = 0
    pool_idx = 0

    for step_idx, spec in enumerate(vgg11_cfg):
        is_last = (step_idx == len(vgg11_cfg) - 1)
        if spec == "M":
            pool_idx += 1
            out_name = "Y" if is_last else f"pool{pool_idx}_out"
            nodes.append(
                helper.make_node(
                    "MaxPool", [cur], [out_name],
                    kernel_shape=[2, 2], strides=[2, 2], name=f"pool{pool_idx}",
                )
            )
            cur = out_name
        else:
            conv_idx += 1
            out_c = int(spec)
            w_name, b_name = f"conv{conv_idx}_w", f"conv{conv_idx}_b"
            if pretrained_convs is not None:
                m = pretrained_convs[conv_idx - 1]
                w_arr = m.weight.detach().cpu().numpy().astype(np.float32)
                b_arr = m.bias.detach().cpu().numpy().astype(np.float32)
            else:
                fan_in = in_c * 3 * 3
                w_arr = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(out_c, in_c, 3, 3)).astype(np.float32)
                b_arr = rng.normal(0.0, 0.02, size=(out_c,)).astype(np.float32)
            initializers.append(numpy_helper.from_array(w_arr, name=w_name))
            initializers.append(numpy_helper.from_array(b_arr, name=b_name))

            c_out = f"conv{conv_idx}_raw"
            r_out = f"conv{conv_idx}_out"
            nodes.append(
                helper.make_node(
                    "Conv", [cur, w_name, b_name], [c_out],
                    strides=[1, 1], pads=[1, 1, 1, 1], name=f"conv{conv_idx}",
                )
            )
            nodes.append(helper.make_node("Relu", [c_out], [r_out], name=f"relu{conv_idx}"))
            cur = r_out
            in_c = out_c

    graph = helper.make_graph(
        nodes,
        "VGG11_Features",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 512, 7, 7])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)

    out_model.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_model)

    x_data = _synth_rgb_image(rng, 224, 224)
    out_inputs.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_inputs, X=x_data)


def main():
    parser = argparse.ArgumentParser(description="Generate ONNX benchmark models")
    parser.add_argument(
        "--arch",
        choices=["deep_res_mlp", "mini_mobilenet", "mini_convnet", "vgg11_features"],
        default="deep_res_mlp",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64, help="Batch size for deep_res_mlp")
    parser.add_argument("--spatial", type=int, default=1024, help="Spatial pixels (H*W) for mini_mobilenet")
    parser.add_argument("--weights", choices=["random", "pretrained"], default="random")
    args = parser.parse_args()
    if args.arch == "mini_mobilenet":
        build_mini_mobilenet(args.model, args.inputs, spatial=args.spatial)
    elif args.arch == "mini_convnet":
        build_mini_convnet(args.model, args.inputs)
    elif args.arch == "vgg11_features":
        build_vgg11_features(args.model, args.inputs, weights_mode=args.weights)
    else:
        build_deep_res_mlp(args.model, args.inputs, batch=args.batch)


if __name__ == "__main__":
    main()
