"""Run ONNX Runtime CPU for golden reference outputs and INT8 calibration scales."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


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
        else:
            raise ValueError(f"Unsupported op in fallback: {node.op_type}")
    return env


def run_reference_and_calibrate(
    model_path: Path, inputs_path: Path
) -> tuple[dict[str, np.ndarray], dict[str, float], str]:
    """Return (golden_outputs, calibration_scales, backend_name)."""
    model = onnx.load(model_path)
    inputs = {k: np.asarray(v, dtype=np.float32) for k, v in np.load(inputs_path).items()}
    orig_outputs = [o.name for o in model.graph.output]

    # Expose every activation tensor as a graph output to collect calibration ranges.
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
