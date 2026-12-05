"""Import an ONNX graph (MatMul, Conv, MaxPool, Add, Relu + FP32 weights) into Top Dialect MLIR.

Automatically uses external binary weights (top.weight + raw_weights.bin) when total weight size
exceeds 1 MiB (e.g. VGG-11 Features ~35 MiB), keeping MLIR text < 10 KB. Smaller models keep
inline arith.constant hex encoding for backward compatibility.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

EXTERNAL_WEIGHT_THRESHOLD_BYTES = 1 * 1024 * 1024  # 1 MiB


def _tensor_type(shape: tuple[int, ...]) -> str:
    return f"tensor<{'x'.join(str(d) for d in shape)}xf32>"


def _dense_hex(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return f'dense<"0x{raw.hex().upper()}">'


def _extract_shape(vi) -> tuple[int, ...]:
    return tuple(d.dim_value for d in vi.type.tensor_type.shape.dim)


def _node_ints_attr(node, attr_name: str, default: list[int]) -> list[int]:
    for attr in node.attribute:
        if attr.name == attr_name:
            return list(attr.ints)
    return list(default)


def import_onnx_to_top_mlir(model_path: Path, weights_bin_path: Path | None = None) -> str:
    model = onnx.load(model_path)
    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph

    init_map = {init.name: np.ascontiguousarray(numpy_helper.to_array(init), dtype="<f4") for init in graph.initializer}
    total_weight_bytes = sum(arr.nbytes for arr in init_map.values())
    use_external = (weights_bin_path is not None) or (total_weight_bytes > EXTERNAL_WEIGHT_THRESHOLD_BYTES)
    if use_external and weights_bin_path is None:
        weights_bin_path = model_path.parent / "raw_weights.bin"

    shapes: dict[str, tuple[int, ...]] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            dims = _extract_shape(vi)
            if dims and all(d > 0 for d in dims):
                shapes[vi.name] = dims
    for name, arr in init_map.items():
        shapes[name] = tuple(arr.shape)

    inputs = [vi for vi in graph.input if vi.name not in init_map]
    outputs = list(graph.output)

    ssa: dict[str, str] = {}
    arg_strs = []
    for i, vi in enumerate(inputs):
        sym = f"%arg{i}"
        ssa[vi.name] = sym
        arg_strs.append(f'{sym}: {_tensor_type(shapes[vi.name])} {{onnx.name = "{vi.name}"}}')

    ret_types = ", ".join(_tensor_type(shapes[vi.name]) for vi in outputs)
    func_attrs = f' attributes {{top.weights_file = "{weights_bin_path.resolve()}"}}' if use_external else ""
    lines = ["module {", f"  func.func @main({', '.join(arg_strs)}) -> ({ret_types}){func_attrs} {{"]

    # Emit initializers either as external top.weight references or inline arith.constant.
    const_idx = 0
    if use_external:
        weights_bin_path.parent.mkdir(parents=True, exist_ok=True)
        chunks = []
        cur_off = 0
        for name, arr in init_map.items():
            sym = f"%cst_{const_idx}"
            const_idx += 1
            ssa[name] = sym
            raw = arr.tobytes()
            sz = len(raw)
            chunks.append(raw)
            ty = _tensor_type(tuple(arr.shape))
            lines.append(
                f'    {sym} = "top.weight"() <{{file_offset = {cur_off} : i64, size_bytes = {sz} : i64}}> '
                f'{{onnx.name = "{name}"}} : () -> {ty}'
            )
            cur_off += sz
        weights_bin_path.write_bytes(b"".join(chunks))
    else:
        for name, arr in init_map.items():
            sym = f"%cst_{const_idx}"
            const_idx += 1
            ssa[name] = sym
            ty = _tensor_type(tuple(arr.shape))
            lines.append(
                f'    {sym} = arith.constant {{onnx.name = "{name}"}} {_dense_hex(arr)} : {ty}'
            )

    # Emit Top Dialect ops in topological order.
    op_idx = 0
    for node in graph.node:
        out_name = node.output[0]
        res = f"%v{op_idx}"
        op_idx += 1
        out_ty = _tensor_type(shapes[out_name])

        if node.op_type == "MatMul":
            a, b = ssa[node.input[0]], ssa[node.input[1]]
            a_ty, b_ty = _tensor_type(shapes[node.input[0]]), _tensor_type(shapes[node.input[1]])
            lines.append(
                f'    {res} = "top.matmul"({a}, {b}) {{onnx.name = "{out_name}"}} : ({a_ty}, {b_ty}) -> {out_ty}'
            )
        elif node.op_type == "Add":
            a, b = ssa[node.input[0]], ssa[node.input[1]]
            a_ty, b_ty = _tensor_type(shapes[node.input[0]]), _tensor_type(shapes[node.input[1]])
            lines.append(
                f'    {res} = "top.add"({a}, {b}) {{onnx.name = "{out_name}"}} : ({a_ty}, {b_ty}) -> {out_ty}'
            )
        elif node.op_type == "Relu":
            x = ssa[node.input[0]]
            x_ty = _tensor_type(shapes[node.input[0]])
            lines.append(
                f'    {res} = "top.relu"({x}) {{onnx.name = "{out_name}"}} : ({x_ty}) -> {out_ty}'
            )
        elif node.op_type == "Conv":
            strides = _node_ints_attr(node, "strides", [1, 1])
            pads = _node_ints_attr(node, "pads", [0, 0, 0, 0])
            sh, sw = strides[0], strides[1]
            ph, pw = pads[0], pads[1]
            x, w = ssa[node.input[0]], ssa[node.input[1]]
            x_ty, w_ty = _tensor_type(shapes[node.input[0]]), _tensor_type(shapes[node.input[1]])
            if len(node.input) >= 3 and node.input[2]:
                b = ssa[node.input[2]]
                b_ty = _tensor_type(shapes[node.input[2]])
                ops_str = f"{x}, {w}, {b}"
                tys_str = f"{x_ty}, {w_ty}, {b_ty}"
            else:
                ops_str = f"{x}, {w}"
                tys_str = f"{x_ty}, {w_ty}"
            lines.append(
                f'    {res} = "top.conv2d"({ops_str}) '
                f'<{{has_relu = false, pad_h = {ph} : i64, pad_w = {pw} : i64, '
                f'stride_h = {sh} : i64, stride_w = {sw} : i64}}> '
                f'{{onnx.name = "{out_name}"}} : ({tys_str}) -> {out_ty}'
            )
        elif node.op_type == "MaxPool":
            kshape = _node_ints_attr(node, "kernel_shape", [2, 2])
            strides = _node_ints_attr(node, "strides", kshape)
            pads = _node_ints_attr(node, "pads", [0, 0, 0, 0])
            kh, kw = kshape[0], kshape[1]
            sh, sw = strides[0], strides[1]
            ph, pw = pads[0], pads[1]
            x = ssa[node.input[0]]
            x_ty = _tensor_type(shapes[node.input[0]])
            lines.append(
                f'    {res} = "top.maxpool2d"({x}) '
                f'<{{kernel_h = {kh} : i64, kernel_w = {kw} : i64, '
                f'pad_h = {ph} : i64, pad_w = {pw} : i64, '
                f'stride_h = {sh} : i64, stride_w = {sw} : i64}}> '
                f'{{onnx.name = "{out_name}"}} : ({x_ty}) -> {out_ty}'
            )
        else:
            raise ValueError(f"Unsupported ONNX op: {node.op_type}")

        ssa[out_name] = res

    ret_vals = ", ".join(ssa[vi.name] for vi in outputs)
    lines.append(f"    return {ret_vals} : {ret_types}")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Import ONNX model to Top Dialect MLIR")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights-bin", type=Path, default=None)
    args = parser.parse_args()
    mlir_text = import_onnx_to_top_mlir(args.model, weights_bin_path=args.weights_bin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(mlir_text, encoding="utf-8")


if __name__ == "__main__":
    main()
