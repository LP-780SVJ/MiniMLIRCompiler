"""One-command E2E benchmark: compile DeepResMLP across O0->O4, simulate & compare accuracy/perf."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from frontend.calibrate import run_reference_and_calibrate
from frontend.generate_network import build_deep_res_mlp
from frontend.onnx_importer import import_onnx_to_top_mlir
from sim.simulator import simulate


def compute_accuracy(actual: np.ndarray, ref: np.ndarray) -> dict:
    a = actual.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    diff = np.abs(a - r)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    cos_sim = float(np.dot(a, r) / (np.linalg.norm(a) * np.linalg.norm(r) + 1e-12))
    noise_pow = float(np.mean((a - r) ** 2))
    sig_pow = float(np.mean(r ** 2))
    sqnr_db = 10.0 * np.log10(sig_pow / (noise_pow + 1e-15)) if noise_pow > 0 else 120.0
    top1_match = float(np.mean(np.argmax(actual, axis=-1) == np.argmax(ref, axis=-1))) * 100.0
    return {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "cosine_sim": cos_sim,
        "sqnr_db": float(sqnr_db),
        "top1_match_pct": top1_match,
    }


def _run(cmd: list[str]):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{res.stderr}")


def compile_and_simulate(
    level_name: str,
    top_mlir: Path,
    inputs: dict[str, np.ndarray],
    golden: dict[str, np.ndarray],
    calib_path: Path,
    hw_config: Path,
    mini_opt: Path,
    codegen: Path,
    work_dir: Path,
    fuse: bool,
    tiling_mode: str,
    double_buffer: bool,
    quantize: bool,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    cur_mlir = top_mlir

    # 1. Graph-level Fusion Pass (Top Dialect)
    if fuse:
        fused_mlir = work_dir / "02-fused.mlir"
        _run([str(mini_opt), str(cur_mlir), "--pass-pipeline=builtin.module(func.func(top-fuse))", "-o", str(fused_mlir)])
        cur_mlir = fused_mlir

    # 2. Lower Top -> NPU Compute Dialect
    npu_mlir = work_dir / "03-npu.mlir"
    _run([str(mini_opt), str(cur_mlir), "--top-to-npu", "-o", str(npu_mlir)])
    cur_mlir = npu_mlir

    # 3. Optional INT8 Symmetric Quantization Pass
    if quantize:
        q_mlir = work_dir / "03b-quantized.mlir"
        _run([
            str(mini_opt), str(cur_mlir),
            f"--pass-pipeline=builtin.module(func.func(npu-quantize{{calib={calib_path}}}))",
            "-o", str(q_mlir),
        ])
        cur_mlir = q_mlir

    # 4. Tiling & On-Chip Reuse Pass
    tiled_mlir = work_dir / "04-tiled.mlir"
    _run([
        str(mini_opt), str(cur_mlir),
        f"--pass-pipeline=builtin.module(func.func(npu-tiling{{config={hw_config} mode={tiling_mode}}}))",
        "-o", str(tiled_mlir),
    ])

    # 5. DRAM/SRAM Allocation + Command IR Lowering (+ optional Double Buffering)
    cmd_mlir = work_dir / "05-cmd.mlir"
    db_flag = "true" if double_buffer else "false"
    _run([
        str(mini_opt), str(tiled_mlir),
        f"--pass-pipeline=builtin.module(func.func(npu-lower-to-cmd{{config={hw_config} double-buffer={db_flag}}}))",
        "-o", str(cmd_mlir),
    ])

    # 6. CodeGen -> program.json + weights.bin
    pkg_dir = work_dir / "package"
    _run([str(codegen), f"--input={cmd_mlir}", f"--out-dir={pkg_dir}"])

    # 7. Fast Functional + Cycle-Accurate Simulation
    outputs, metrics = simulate(pkg_dir, inputs, hw_config)
    out_name = next(iter(golden))
    acc = compute_accuracy(outputs[out_name], golden[out_name])

    return {"level": level_name, "quantized": quantize, "metrics": metrics, "accuracy": acc}


def run_benchmark(
    out_dir: Path,
    mini_opt: Path,
    codegen: Path,
    hw_config: Path,
    batch: int = 64,
    quiet: bool = False,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "deep_res_mlp.onnx"
    inputs_path = out_dir / "inputs.npz"
    build_deep_res_mlp(model_path, inputs_path, batch=batch)

    # Golden reference & INT8 calibration from ONNX Runtime CPU.
    golden, scales, ref_backend = run_reference_and_calibrate(model_path, inputs_path)
    calib_path = out_dir / "calibration.json"
    calib_path.write_text(json.dumps({"backend": ref_backend, "scales": scales}, indent=2))
    inputs = {k: np.asarray(v, dtype=np.float32) for k, v in np.load(inputs_path).items()}

    # Frontend: ONNX -> Top Dialect MLIR.
    top_mlir = out_dir / "01-top.mlir"
    top_mlir.write_text(import_onnx_to_top_mlir(model_path), encoding="utf-8")

    levels = [
        ("O0 Baseline (FP32, 16^3, Sync)",     False, "naive",     False, False),
        ("O1 +Graph Fusion (MatMul+Bias+ReLU)", True,  "naive",     False, False),
        ("O2 +SRAM Tiling & Input Reuse",       True,  "optimized", False, False),
        ("O3 +Double-Buffer Async DMA",         True,  "optimized", True,  False),
        ("O4 +INT8 Symmetric Quantization",     True,  "optimized", True,  True),
    ]

    results = []
    for idx, (label, fuse, tmode, db, quant) in enumerate(levels):
        r = compile_and_simulate(
            label, top_mlir, inputs, golden, calib_path, hw_config,
            mini_opt, codegen, out_dir / f"O{idx}", fuse, tmode, db, quant,
        )
        results.append(r)

    if not quiet:
        base_cycles = results[0]["metrics"]["total_cycles"]
        print(f"\n=== MiniNPUCompiler Benchmark: DeepResMLP (Batch={batch}, 5 Linear + Residual Skip) ===")
        print(f"Golden Reference : {ref_backend}")
        print(f"Hardware Target  : {hw_config.name}\n")
        header = (
            f"{'Optimization Level':<36} | {'Cycles':>10} | {'Time(ms)':>8} | {'Speedup':>7} | "
            f"{'DRAM(KB)':>8} | {'Overlap':>7} | {'MAC Util':>8} | {'Sim(ms)':>7} | {'Accuracy'}"
        )
        print(header)
        print("-" * len(header))
        for r in results:
            m, a = r["metrics"], r["accuracy"]
            speedup = base_cycles / m["total_cycles"]
            acc_str = (
                f"cos={a['cosine_sim']:.5f} top1={a['top1_match_pct']:.0f}%"
                if r["quantized"]
                else f"max_err={a['max_abs_err']:.2e}"
            )
            print(
                f"{r['level']:<36} | {m['total_cycles']:>10,d} | {m['estimated_time_ms']:>8.3f} | "
                f"{speedup:>6.2f}x | {m['dram_total_bytes']/1024.0:>8.1f} | {m['overlap_pct']:>6.1f}% | "
                f"{m['mac_util_pct']:>7.1f}% | {m['sim_wall_ms']:>7.1f} | {acc_str}"
            )
        print()

    (out_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description="Run MiniNPUCompiler O0->O4 performance benchmark")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "build" / "benchmark")
    parser.add_argument("--opt", type=Path, default=REPO_ROOT / "build" / "bin" / "mini-opt")
    parser.add_argument("--codegen", type=Path, default=REPO_ROOT / "build" / "bin" / "mini-npu-codegen")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "virtual-npu-v1.json")
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    run_benchmark(args.out_dir, args.opt, args.codegen, args.config, batch=args.batch)


if __name__ == "__main__":
    main()
