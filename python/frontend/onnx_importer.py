"""Import an ONNX graph (MatMul, Add, Relu + FP32 initializers) into Top Dialect MLIR."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


def _tensor_type(shape: tuple[int, ...]) -> str:
    return f"tensor<{'x'.join(str(d) for d in shape)}xf32>"


def _dense_hex(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return f'dense<"0x{raw.hex().upper()}">'


def _extract_shape(vi) -> tuple[int, ...]:
    return tuple(d.dim_value for d in vi.type.tensor_type.shape.dim)


def import_onnx_to_top_mlir(model_path: Path) -> str:
    model = onnx.load(model_path)
    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph

    init_map = {init.name: numpy_helper.to_array(init).astype(np.float32) for init in graph.initializer}
    shapes: dict[str, tuple[int, ...]] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            dims = _extract_shape(vi)
            if dims and all(d > 0 for d in dims):
                shapes[vi.name] = dims
    for name, arr in init_map.items():
        shapes[name] = tuple(arr.shape)

    # Function inputs (excluding initializers).
    inputs = [vi for vi in graph.input if vi.name not in init_map]
    outputs = list(graph.output)

    ssa: dict[str, str] = {}
    arg_strs = []
    for i, vi in enumerate(inputs):
        sym = f"%arg{i}"
        ssa[vi.name] = sym
        arg_strs.append(f'{sym}: {_tensor_type(shapes[vi.name])} {{onnx.name = "{vi.name}"}}')

    ret_types = ", ".join(_tensor_type(shapes[vi.name]) for vi in outputs)
    lines = ["module {", f"  func.func @main({', '.join(arg_strs)}) -> ({ret_types}) {{"]

    # Emit FP32 initializers as arith.constant with exact bit-level hex encoding.
    const_idx = 0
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
    args = parser.parse_args()
    mlir_text = import_onnx_to_top_mlir(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(mlir_text, encoding="utf-8")


if __name__ == "__main__":
    main()
