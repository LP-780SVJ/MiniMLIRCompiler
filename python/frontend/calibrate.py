"""Run ONNX Runtime CPU for golden reference outputs, INT8 calibration scales, and latency timing."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _node_ints(node, name: str, default: list[int]) -> list[int]:
    for a in node.attribute:
        if a.name == name:
            return list(a.ints)
    return list(default)


def _run_numpy_fallback(model: onnx.ModelProto, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Independent pure-NumPy evaluator used only if onnxruntime is unavailable."""
    env = {init.name: numpy_helper.to_array(init).astype(np.float32) for init in model.graph.initializer}
    env.update({k: np.asarray(v, dtype=np.float32) for k, v in inputs.items()})
    for node in model.graph.node:
        if node.op_type == "MatMul":
            env[node.output[0]] = env[node.input[0]] @ env[node.input[1]]
        elif node.op_type == "Add":
            env[node.output[0]] = env[node.input[0]] + env[node.input[1]]
        elif node.op_type == "Relu":
            env[node.output[0]] = np.maximum(env[node.input[0]], 0.0)
        elif node.op_type == "Conv":
            x = env[node.input[0]]
            w = env[node.input[1]]
            b = env[node.input[2]] if len(node.input) >= 3 and node.input[2] else None
            sh, sw = _node_ints(node, "strides", [1, 1])[:2]
            pt, pl, pb, pr = _node_ints(node, "pads", [0, 0, 0, 0])[:4]
            if pt or pb or pl or pr:
                x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant")
            n, ci, _, _ = x.shape
            co, _, kh, kw = w.shape
            win = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw, :, :]
            ho, wo = win.shape[2], win.shape[3]
            col = win.transpose(0, 1, 4, 5, 2, 3).reshape(n, ci * kh * kw, ho * wo)
            out = (w.reshape(co, ci * kh * kw) @ col[0]).reshape(1, co, ho, wo)
            if b is not None:
                out = out + b.reshape(1, co, 1, 1)
            env[node.output[0]] = out.astype(np.float32)
        elif node.op_type == "MaxPool":
            x = env[node.input[0]]
            kh, kw = _node_ints(node, "kernel_shape", [2, 2])[:2]
            sh, sw = _node_ints(node, "strides", [kh, kw])[:2]
            win = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw, :, :]
            env[node.output[0]] = win.max(axis=(-2, -1)).astype(np.float32)
        else:
            raise ValueError(f"Unsupported op in fallback: {node.op_type}")
    return env


def measure_ort_cpu_ms(model_path: Path, inputs: dict[str, np.ndarray], warmup: int = 1, repeats: int = 3) -> float:
    """Measure clean inference wall time (ms) of the original ONNX model on ONNX Runtime CPU."""
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        out_names = [o.name for o in sess.get_outputs()]
        for _ in range(warmup):
            sess.run(out_names, inputs)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            sess.run(out_names, inputs)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))
    except ImportError:
        model = onnx.load(model_path)
        t0 = time.perf_counter()
        _run_numpy_fallback(model, inputs)
        return (time.perf_counter() - t0) * 1000.0


def run_reference_and_calibrate(
    model_path: Path, inputs_path: Path
) -> tuple[dict[str, np.ndarray], dict[str, float], str]:
    """Return (golden_outputs, calibration_scales, backend_name)."""
    model = onnx.load(model_path)
    inputs = {k: np.asarray(v, dtype=np.float32) for k, v in np.load(inputs_path).items()}
    orig_outputs = [o.name for o in model.graph.output]

    calib_model = copy.deepcopy(model)
    existing = {o.name for o in calib_model.graph.output}
    all_acts = list(existing)
    for node in calib_model.graph.node:
        for out in node.output:
            if out not in existing:
                calib_model.graph.output.append(
                    helper.make_tensor_value_info(out, TensorProto.FLOAT, None)
                )
                existing.add(out)
                all_acts.append(out)

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(
            calib_model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        outs = sess.run(all_acts, inputs)
        tensor_vals = dict(inputs)
        tensor_vals.update(zip(all_acts, outs))
        backend = f"ONNX Runtime {ort.__version__} (CPU)"
    except ImportError:
        tensor_vals = _run_numpy_fallback(model, inputs)
        backend = "NumPy Reference (fallback)"

    golden = {name: np.asarray(tensor_vals[name], dtype=np.float32) for name in orig_outputs}
    scales = {}
    for name, arr in tensor_vals.items():
        max_abs = float(np.max(np.abs(arr))) if arr.size else 1.0
        scales[name] = max(max_abs / 127.0, 1e-8)
    return golden, scales, backend


def main():
    parser = argparse.ArgumentParser(description="Generate golden reference & INT8 calibration scales")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--calib-out", type=Path, required=True)
    parser.add_argument("--ref-out", type=Path, required=True)
    args = parser.parse_args()

    golden, scales, backend = run_reference_and_calibrate(args.model, args.inputs)
    args.calib_out.parent.mkdir(parents=True, exist_ok=True)
    args.calib_out.write_text(json.dumps({"backend": backend, "scales": scales}, indent=2))
    args.ref_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.ref_out, **golden)


if __name__ == "__main__":
    main()
