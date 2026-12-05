"""One-command E2E benchmark across 4 networks (DeepResMLP, MiniMobileNet, MiniConvNet, VGG-11 Features):
  - Compiles O0 -> O4 via mini-opt & mini-npu-codegen
  - Runs fast vectorized Functional + Cycle-Accurate Simulator
  - Compares numerical accuracy & execution time against ONNX Runtime CPU
  - Reports per-layer SRAM overflow, 2D/4D Tiling & Overlap/Halo strategies
"""

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from frontend.calibrate import measure_ort_cpu_ms, run_reference_and_calibrate
from frontend.generate_network import (
    build_deep_res_mlp,
    build_mini_convnet,
    build_mini_mobilenet,
    build_vgg11_features,
)
from frontend.onnx_importer import import_onnx_to_top_mlir
from sim.simulator import simulate

_MATMUL_LINE_RE = re.compile(
    r'"npu\.matmul"\([^)]*\)\s*<\{(?P<attrs>[^}]*)\}>'
    r'(?:\s*\{(?P<extra>[^}]*)\})?\s*:\s*\((?P<ins>[^)]*)\)\s*->\s*(?P<out>tensor<[^>]+>)'
)
_CONV_LINE_RE = re.compile(
    r'"npu\.conv2d"\([^)]*\)\s*<\{(?P<attrs>[^}]*)\}>'
    r'(?:\s*\{(?P<extra>[^}]*)\})?\s*:\s*\((?P<ins>[^)]*)\)\s*->\s*(?P<out>tensor<[^>]+>)'
)
_TENSOR_2D_RE = re.compile(r"tensor<(\d+)x(\d+)x(f32|i8)>")
_TENSOR_4D_RE = re.compile(r"tensor<(\d+)x(\d+)x(\d+)x(\d+)x(f32|i8)>")


def _align_up(size: int, align: int) -> int:
    return (size + align - 1) // align * align


def _int_attr(attrs: str, key: str, default: int = 0) -> int:
    am = re.search(rf"\b{key}\s*=\s*(\d+)", attrs)
    return int(am.group(1)) if am else default


#===----------------------------------------------------------------------===#
# 2D MatMul Tiling Summary (DeepResMLP & MiniMobileNet — unchanged schema!)
#===----------------------------------------------------------------------===#

def _parse_tiled_matmuls(mlir_path: Path) -> list[dict]:
    layers = []
    for line in mlir_path.read_text(encoding="utf-8").splitlines():
        if '"npu.matmul"' not in line:
            continue
        m = _MATMUL_LINE_RE.search(line)
        if not m:
            continue
        attrs, extra, ins = m.group("attrs"), m.group("extra") or "", m.group("ins")
        t2d = _TENSOR_2D_RE.findall(ins)
        if len(t2d) < 2:
            continue
        M, K, dtype = int(t2d[0][0]), int(t2d[0][1]), t2d[0][2]
        N = int(t2d[1][1])
        has_bias = len(ins.split(",")) >= 3
        rm = re.search(r'reuse_mode\s*=\s*"([^"]+)"', attrs)
        nm = re.search(r'onnx\.name\s*=\s*"([^"]+)"', extra)
        layers.append({
            "name": nm.group(1) if nm else f"mm_{len(layers)}",
            "M": M,
            "K": K,
            "N": N,
            "elem_bytes": 4 if dtype == "f32" else 1,
            "has_bias": has_bias,
            "tile_m": _int_attr(attrs, "tile_m"),
            "tile_n": _int_attr(attrs, "tile_n"),
            "tile_k": _int_attr(attrs, "tile_k"),
            "reuse_mode": rm.group(1) if rm else "none",
        })
    return layers


def _eval_sram_strategy(layer: dict, sram_bytes: int, align: int, double_buffer: bool) -> dict:
    M, K, N = layer["M"], layer["K"], layer["N"]
    tm, tn, tk = layer["tile_m"], layer["tile_n"], layer["tile_k"]
    eb = layer["elem_bytes"]
    num_m = math.ceil(M / tm)
    num_n = math.ceil(N / tn)
    num_k = math.ceil(K / tk)

    c_size = _align_up(tm * tn * 4, align)
    bias_size = _align_up(tn * 4, align) if layer["has_bias"] else 0
    a_slice = _align_up(tm * tk * eb, align)
    b_slice = _align_up(tk * tn * eb, align)

    want_reuse = (layer["reuse_mode"] == "stationary_a") and (num_n > 1)
    b_banks = 2 if (double_buffer and num_k >= 2) else 1
    pin_a = want_reuse and (c_size + bias_size + num_k * a_slice + b_banks * b_slice <= sram_bytes)

    use_db = False
    if double_buffer and num_k >= 2:
        needed = (
            c_size + bias_size + num_k * a_slice + 2 * b_slice
            if pin_a
            else c_size + bias_size + 2 * (a_slice + b_slice)
        )
        use_db = needed <= sram_bytes

    sram_used = (
        c_size
        + bias_size
        + (num_k if pin_a else (2 if use_db else 1)) * a_slice
        + (2 if use_db else 1) * b_slice
    )
    if pin_a and use_db:
        label = f"Pin-A({num_n}x)+DB"
    elif pin_a:
        label = f"Pin-A({num_n}x)"
    elif use_db:
        label = f"Stream-DB(K={num_k})"
    else:
        label = "Stream"
    return {
        "num_m": num_m,
        "num_n": num_n,
        "num_k": num_k,
        "total_tiles": num_m * num_n * num_k,
        "pin_a": pin_a,
        "use_db": use_db,
        "sram_used_bytes": sram_used,
        "label": label,
    }


def summarize_tiling_plan(tiled_fp32_path: Path, tiled_int8_path: Path, hw_config_path: Path) -> list[dict]:
    hw = json.loads(hw_config_path.read_text(encoding="utf-8"))
    sram_bytes = int(hw["memory"]["sram_bytes"])
    align = int(hw["memory"]["alignment_bytes"])

    fp32_layers = _parse_tiled_matmuls(tiled_fp32_path)
    int8_layers = _parse_tiled_matmuls(tiled_int8_path)
    summary = []
    for f_l, q_l in zip(fp32_layers, int8_layers):
        M, K, N = f_l["M"], f_l["K"], f_l["N"]
        in_bytes = M * K * 4
        out_bytes = M * N * 4
        o0_tiles = math.ceil(M / 16) * math.ceil(N / 16) * math.ceil(K / 16)
        fp32_st = _eval_sram_strategy(f_l, sram_bytes, align, double_buffer=True)
        int8_st = _eval_sram_strategy(q_l, sram_bytes, align, double_buffer=True)
        summary.append({
            "name": f_l["name"],
            "shape": [M, K, N],
            "input_a_kb": in_bytes / 1024.0,
            "input_a_sram_x": in_bytes / float(sram_bytes),
            "output_c_kb": out_bytes / 1024.0,
            "output_c_sram_x": out_bytes / float(sram_bytes),
            "o0_tiles": o0_tiles,
            "o2_tiles": fp32_st["total_tiles"],
            "tile_grid": [fp32_st["num_m"], fp32_st["num_n"], fp32_st["num_k"]],
            "tile_size": [f_l["tile_m"], f_l["tile_n"], f_l["tile_k"]],
            "fp32_pin_a": fp32_st["pin_a"],
            "fp32_use_db": fp32_st["use_db"],
            "fp32_strategy": fp32_st["label"],
            "fp32_sram_kb": fp32_st["sram_used_bytes"] / 1024.0,
            "int8_pin_a": int8_st["pin_a"],
            "int8_use_db": int8_st["use_db"],
            "int8_strategy": int8_st["label"],
            "int8_sram_kb": int8_st["sram_used_bytes"] / 1024.0,
        })
    return summary


#===----------------------------------------------------------------------===#
# 4D Conv2D Tiling & Overlap Summary (MiniConvNet & VGG-11 Features)
#===----------------------------------------------------------------------===#

def _parse_tiled_convs(mlir_path: Path) -> list[dict]:
    layers = []
    for line in mlir_path.read_text(encoding="utf-8").splitlines():
        if '"npu.conv2d"' not in line:
            continue
        m = _CONV_LINE_RE.search(line)
        if not m:
            continue
        attrs, extra, ins, out_s = m.group("attrs"), m.group("extra") or "", m.group("ins"), m.group("out")
        t4d_ins = _TENSOR_4D_RE.findall(ins)
        t4d_out = _TENSOR_4D_RE.findall(out_s)
        if len(t4d_ins) < 2 or not t4d_out:
            continue
        _, Ci, Hi, Wi, dtype = int(t4d_ins[0][0]), int(t4d_ins[0][1]), int(t4d_ins[0][2]), int(t4d_ins[0][3]), t4d_ins[0][4]
        Co, _, Kh, Kw, _ = int(t4d_ins[1][0]), int(t4d_ins[1][1]), int(t4d_ins[1][2]), int(t4d_ins[1][3]), t4d_ins[1][4]
        _, _, Ho, Wo, _ = int(t4d_out[0][0]), int(t4d_out[0][1]), int(t4d_out[0][2]), int(t4d_out[0][3]), t4d_out[0][4]
        rm = re.search(r'reuse_mode\s*=\s*"([^"]+)"', attrs)
        nm = re.search(r'onnx\.name\s*=\s*"([^"]+)"', extra)
        layers.append({
            "name": nm.group(1) if nm else f"conv_{len(layers)}",
            "Ci": Ci, "Hi": Hi, "Wi": Wi,
            "Co": Co, "Ho": Ho, "Wo": Wo,
            "Kh": Kh, "Kw": Kw,
            "sh": _int_attr(attrs, "stride_h", 1),
            "sw": _int_attr(attrs, "stride_w", 1),
            "elem_bytes": 4 if dtype == "f32" else 1,
            "th": _int_attr(attrs, "tile_h"),
            "tw": _int_attr(attrs, "tile_w"),
            "tco": _int_attr(attrs, "tile_co"),
            "tci": _int_attr(attrs, "tile_ci"),
            "reuse_mode": rm.group(1) if rm else "none",
        })
    return layers


def _conv_strategy_label(layer: dict) -> str:
    nh = math.ceil(layer["Ho"] / layer["th"])
    nw = math.ceil(layer["Wo"] / layer["tw"])
    nci = math.ceil(layer["Ci"] / layer["tci"])
    rm = layer["reuse_mode"]
    if rm == "weight_stationary_halo":
        return f"WS+HaloReuse+DB({nh}H)"
    if rm == "weight_stationary":
        return f"WS+DB({nh}x{nw})" if nh * nw >= 2 else "WS(1-tile)"
    return f"Stream-Ci+DB(Ci={nci})"


def summarize_conv_tiling_plan(tiled_fp32_path: Path, tiled_int8_path: Path, hw_config_path: Path) -> list[dict]:
    hw = json.loads(hw_config_path.read_text(encoding="utf-8"))
    sram_bytes = int(hw["memory"]["sram_bytes"])
    fp32_layers = _parse_tiled_convs(tiled_fp32_path)
    int8_layers = _parse_tiled_convs(tiled_int8_path)
    summary = []
    for f_l, q_l in zip(fp32_layers, int8_layers):
        Ho, Wo, Co, Ci = f_l["Ho"], f_l["Wo"], f_l["Co"], f_l["Ci"]
        out_bytes = Co * Ho * Wo * 4
        o0_tiles = math.ceil(Ho / 16) * math.ceil(Wo / 16) * math.ceil(Co / 16) * math.ceil(Ci / 16)
        o2_tiles = (
            math.ceil(Ho / f_l["th"]) * math.ceil(Wo / f_l["tw"])
            * math.ceil(Co / f_l["tco"]) * math.ceil(Ci / f_l["tci"])
        )
        ovl_h = max(0, f_l["Kh"] - f_l["sh"])
        ovl_w = max(0, f_l["Kw"] - f_l["sw"])
        summary.append({
            "name": f_l["name"],
            "out_shape": [Co, Ho, Wo],
            "in_channels": Ci,
            "kernel": [f_l["Kh"], f_l["Kw"]],
            "stride": [f_l["sh"], f_l["sw"]],
            "overlap": [ovl_h, ovl_w],
            "output_kb": out_bytes / 1024.0,
            "output_sram_x": out_bytes / float(sram_bytes),
            "o0_tiles": o0_tiles,
            "o2_tiles": o2_tiles,
            "fp32_tile": [f_l["th"], f_l["tw"], f_l["tco"], f_l["tci"]],
            "int8_tile": [q_l["th"], q_l["tw"], q_l["tco"], q_l["tci"]],
            "fp32_halo_reuse": f_l["reuse_mode"] == "weight_stationary_halo",
            "int8_halo_reuse": q_l["reuse_mode"] == "weight_stationary_halo",
            "fp32_strategy": _conv_strategy_label(f_l),
            "int8_strategy": _conv_strategy_label(q_l),
        })
    return summary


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
        qw_bin = work_dir / "weights_i8.bin"
        _run([
            str(mini_opt), str(cur_mlir),
            f"--pass-pipeline=builtin.module(func.func(npu-quantize{{calib={calib_path} qweights={qw_bin}}}))",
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

    # 5. DRAM/SRAM Allocation + Command IR Lowering (+ Double Buffering & Halo Reuse)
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
    model: str = "deep_res_mlp",
    spatial: int = 1024,
    weights_mode: str = "random",
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs_path = out_dir / "inputs.npz"
    is_conv_model = model in ("mini_convnet", "vgg11_features")

    if model == "mini_mobilenet":
        model_path = out_dir / "mini_mobilenet.onnx"
        build_mini_mobilenet(model_path, inputs_path, spatial=spatial)
        side = int(math.isqrt(spatial))
        grid_desc = f"{side}x{side} -> M={spatial}" if side * side == spatial else f"M={spatial}"
        title = f"MiniMobileNet ({grid_desc}, 3 Inverted Residual Blocks + Head, 7 Linear + 2 Residual)"
    elif model == "deep_res_mlp":
        model_path = out_dir / "deep_res_mlp.onnx"
        build_deep_res_mlp(model_path, inputs_path, batch=batch)
        title = f"DeepResMLP (Batch={batch}, 5 Linear + Residual Skip)"
    elif model == "mini_convnet":
        model_path = out_dir / "mini_convnet.onnx"
        build_mini_convnet(model_path, inputs_path)
        title = "MiniConvNet (1x3x68x68, 5x5/3x3/1x1 Conv + MaxPool + 4D Residual, Odd Tails)"
    elif model == "vgg11_features":
        model_path = out_dir / "vgg11_features.onnx"
        build_vgg11_features(model_path, inputs_path, weights_mode=weights_mode)
        title = f"VGG-11 Features (1x3x224x224 -> 1x512x7x7, 8 Conv3x3 + 5 MaxPool, weights={weights_mode})"
    else:
        raise ValueError(f"Unsupported benchmark model: {model}")

    # Golden reference, INT8 calibration & clean ONNX Runtime CPU timing.
    golden, scales, ref_backend = run_reference_and_calibrate(model_path, inputs_path)
    calib_path = out_dir / "calibration.json"
    calib_path.write_text(json.dumps({"backend": ref_backend, "scales": scales}, indent=2))
    inputs = {k: np.asarray(v, dtype=np.float32) for k, v in np.load(inputs_path).items()}
    ort_cpu_ms = measure_ort_cpu_ms(model_path, inputs)

    # Frontend: ONNX -> Top Dialect MLIR (auto external weights for >1 MiB models).
    top_mlir = out_dir / "01-top.mlir"
    top_mlir.write_text(import_onnx_to_top_mlir(model_path), encoding="utf-8")

    if is_conv_model:
        levels = [
            ("O0 Baseline (FP32, 16x16 HW, Sync)",   False, "naive",     False, False),
            ("O1 +Graph Fusion (Conv+ReLU/Add)",     True,  "naive",     False, False),
            ("O2 +4D SRAM Tiling (H-First & WS)",    True,  "optimized", False, False),
            ("O3 +Halo LineBuf Reuse & Async DB",    True,  "optimized", True,  False),
            ("O4 +INT8 Symmetric Quantization",      True,  "optimized", True,  True),
        ]
    else:
        levels = [
            ("O0 Baseline (FP32, 16^3, Sync)",       False, "naive",     False, False),
            ("O1 +Graph Fusion (MatMul+Bias+ReLU)",  True,  "naive",     False, False),
            ("O2 +SRAM Tiling & Input Reuse",        True,  "optimized", False, False),
            ("O3 +Double-Buffer Async DMA",          True,  "optimized", True,  False),
            ("O4 +INT8 Symmetric Quantization",      True,  "optimized", True,  True),
        ]

    results = []
    for idx, (label, fuse, tmode, db, quant) in enumerate(levels):
        r = compile_and_simulate(
            label, top_mlir, inputs, golden, calib_path, hw_config,
            mini_opt, codegen, out_dir / f"O{idx}", fuse, tmode, db, quant,
        )
        r["ort_cpu_ms"] = ort_cpu_ms
        r["ref_backend"] = ref_backend
        results.append(r)

    if is_conv_model:
        tiling_summary = summarize_conv_tiling_plan(
            out_dir / "O2" / "04-tiled.mlir",
            out_dir / "O4" / "04-tiled.mlir",
            hw_config,
        )
    else:
        tiling_summary = summarize_tiling_plan(
            out_dir / "O2" / "04-tiled.mlir",
            out_dir / "O4" / "04-tiled.mlir",
            hw_config,
        )
    (out_dir / "tiling_summary.json").write_text(json.dumps(tiling_summary, indent=2))

    if not quiet:
        hw = json.loads(hw_config.read_text(encoding="utf-8"))
        sram_kb = hw["memory"]["sram_bytes"] / 1024.0
        base_cycles = results[0]["metrics"]["total_cycles"]
        print(f"\n=== MiniNPUCompiler Benchmark: {title} ===")
        print(f"Golden Reference : {ref_backend} | ORT CPU Wall Time = {ort_cpu_ms:.2f} ms")
        print(f"Hardware Target  : {hw_config.name} (SRAM = {sram_kb:.0f} KiB)\n")

        if is_conv_model:
            header = (
                f"{'Optimization Level':<36} | {'Cycles':>11} | {'NPU(ms)':>8} | {'Speedup':>7} | "
                f"{'DRAM(KB)':>9} | {'Halo%':>6} | {'SRAM(KB)':>8} | {'Overlap':>7} | {'MAC Util':>8} | {'Sim(ms)':>7} | {'Accuracy'}"
            )
        else:
            header = (
                f"{'Optimization Level':<36} | {'Cycles':>10} | {'NPU(ms)':>8} | {'Speedup':>7} | "
                f"{'DRAM(KB)':>9} | {'SRAM(KB)':>8} | {'Overlap':>7} | {'MAC Util':>8} | {'Sim(ms)':>7} | {'Accuracy'}"
            )
        print(header)
        print("-" * len(header))
        for r in results:
            m, a = r["metrics"], r["accuracy"]
            speedup = base_cycles / m["total_cycles"]
            acc_str = (
                f"cos={a['cosine_sim']:.5f} sqnr={a['sqnr_db']:.1f}dB"
                if (r["quantized"] and is_conv_model)
                else (
                    f"cos={a['cosine_sim']:.5f} top1={a['top1_match_pct']:.0f}%"
                    if r["quantized"]
                    else f"max_err={a['max_abs_err']:.2e}"
                )
            )
            if is_conv_model:
                print(
                    f"{r['level']:<36} | {m['total_cycles']:>11,d} | {m['estimated_time_ms']:>8.3f} | "
                    f"{speedup:>6.2f}x | {m['dram_total_bytes']/1024.0:>9.1f} | {m['halo_pct']:>5.1f}% | "
                    f"{m['sram_peak_bytes']/1024.0:>8.1f} | {m['overlap_pct']:>6.1f}% | "
                    f"{m['mac_util_pct']:>7.1f}% | {m['sim_wall_ms']:>7.1f} | {acc_str}"
                )
            else:
                print(
                    f"{r['level']:<36} | {m['total_cycles']:>10,d} | {m['estimated_time_ms']:>8.3f} | "
                    f"{speedup:>6.2f}x | {m['dram_total_bytes']/1024.0:>9.1f} | {m['sram_peak_bytes']/1024.0:>8.1f} | "
                    f"{m['overlap_pct']:>6.1f}% | {m['mac_util_pct']:>7.1f}% | {m['sim_wall_ms']:>7.1f} | {acc_str}"
                )

        if is_conv_model:
            print(f"\n--- Per-Layer 4D Conv2D SRAM Overflow, Overlap & Tiling Strategy (SRAM = {sram_kb:.0f} KiB) ---")
            t_header = (
                f"{'Layer':<12} | {'Out (CxHxW)':<13} | {'K/S(Ovl)':<9} | {'Out(KB)':>8} | {'vsSRAM':>6} | "
                f"{'O0->O2 Tiles':>13} | {'O2 Tile(H,W,Co,Ci)':<18} | {'O3 FP32 Strategy':<22} | {'O4 INT8 Strategy'}"
            )
            print(t_header)
            print("-" * len(t_header))
            tot_o0, tot_o2 = 0, 0
            for row in tiling_summary:
                Co, Ho, Wo = row["out_shape"]
                kh, kw = row["kernel"]
                sh, _ = row["stride"]
                oh, _ = row["overlap"]
                th, tw, tco, tci = row["fp32_tile"]
                tot_o0 += row["o0_tiles"]
                tot_o2 += row["o2_tiles"]
                tiles_str = f"{row['o0_tiles']:,d}->{row['o2_tiles']:,d}"
                tile_str = f"({th},{tw},{tco},{tci})"
                ks_str = f"{kh}x{kw}/s{sh}({oh})"
                out_str = f"{Co}x{Ho}x{Wo}"
                print(
                    f"{row['name']:<12} | {out_str:<13} | {ks_str:<9} | "
                    f"{row['output_kb']:>8.1f} | {row['output_sram_x']:>5.1f}x | "
                    f"{tiles_str:>13} | {tile_str:<18} | {row['fp32_strategy']:<22} | {row['int8_strategy']}"
                )
            print("-" * len(t_header))
            peak_kb = max(r["output_kb"] for r in tiling_summary)
            peak_x = max(r["output_sram_x"] for r in tiling_summary)
            peak_str = f"Peak {peak_kb:.0f}K"
            tot_tiles_str = f"{tot_o0:,d}->{tot_o2:,d}"
            fewer_str = f"{tot_o0 / max(tot_o2, 1):.1f}x fewer"
            print(
                f"{'TOTAL':<12} | {'':<13} | {'':<9} | {peak_str:>8} | "
                f"{peak_x:>5.1f}x | {tot_tiles_str:>13} | {fewer_str:<18} |\n"
            )
        else:
            print(f"\n--- Per-Layer SRAM Overflow & Tiling Strategy (SRAM Budget = {sram_kb:.0f} KiB) ---")
            t_header = (
                f"{'Layer':<14} | {'Shape (MxKxN)':<16} | {'Act A (KB)':>10} | {'vs SRAM':>7} | "
                f"{'O0->O2 Tiles':>14} | {'Tile Grid (M,N,K)':<17} | {'O3 FP32 Strategy':<17} | {'O4 INT8 Strategy'}"
            )
            print(t_header)
            print("-" * len(t_header))
            tot_o0, tot_o2 = 0, 0
            for row in tiling_summary:
                M, K, N = row["shape"]
                gm, gn, gk = row["tile_grid"]
                tot_o0 += row["o0_tiles"]
                tot_o2 += row["o2_tiles"]
                tiles_str = f"{row['o0_tiles']:,d}->{row['o2_tiles']:,d}"
                grid_str = f"({gm}x{gn}x{gk})"
                print(
                    f"{row['name']:<14} | {f'{M}x{K}x{N}':<16} | {row['input_a_kb']:>10.1f} | "
                    f"{row['input_a_sram_x']:>6.1f}x | {tiles_str:>14} | {grid_str:<17} | "
                    f"{row['fp32_strategy']:<17} | {row['int8_strategy']}"
                )
            print("-" * len(t_header))
            peak_kb = max(r["input_a_kb"] for r in tiling_summary)
            peak_x = max(r["input_a_sram_x"] for r in tiling_summary)
            print(
                f"{'TOTAL':<14} | {'':<16} | {f'Peak {peak_kb:.0f}K':>10} | "
                f"{peak_x:>6.1f}x | {f'{tot_o0:,d}->{tot_o2:,d}':>14} | "
                f"{f'{tot_o0 / max(tot_o2, 1):.1f}x fewer':<17} |\n"
            )

    (out_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description="Run MiniNPUCompiler O0->O4 performance benchmark")
    parser.add_argument(
        "--model",
        choices=["deep_res_mlp", "mini_mobilenet", "mini_convnet", "vgg11_features", "all"],
        default="deep_res_mlp",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "build" / "benchmark")
    parser.add_argument("--opt", type=Path, default=REPO_ROOT / "build" / "bin" / "mini-opt")
    parser.add_argument("--codegen", type=Path, default=REPO_ROOT / "build" / "bin" / "mini-npu-codegen")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "virtual-npu-v1.json")
    parser.add_argument("--batch", type=int, default=64, help="Batch size for deep_res_mlp")
    parser.add_argument("--spatial", type=int, default=1024, help="Spatial pixels (H*W) for mini_mobilenet")
    parser.add_argument("--weights", choices=["random", "pretrained"], default="random")
    args = parser.parse_args()

    if args.model == "all":
        all_specs = [
            ("DeepResMLP",      "deep_res_mlp",   {"batch": args.batch}),
            ("MiniMobileNet",   "mini_mobilenet", {"spatial": args.spatial}),
            ("MiniConvNet",     "mini_convnet",   {}),
            ("VGG-11 Features", "vgg11_features", {"weights_mode": args.weights}),
        ]
        summary_rows = []
        for disp, mname, kwargs in all_specs:
            res = run_benchmark(
                args.out_dir / mname, args.opt, args.codegen, args.config,
                model=mname, **kwargs,
            )
            o0, o3, o4 = res[0], res[3], res[4]
            summary_rows.append((disp, o0, o3, o4))

        print("\n=== 4-Network Cross-Benchmark Summary: ONNX Runtime CPU vs Simulator & Virtual NPU (O0 -> O4) ===")
        hdr = (
            f"{'Network':<16} | {'ORT CPU(ms)':>11} | {'Sim O3(ms)':>10} | {'Sim O4(ms)':>10} | "
            f"{'NPU O0(ms)':>10} | {'NPU O3(ms)':>10} | {'NPU O4(ms)':>10} | {'O0->O4':>7} | {'INT8 Cos':>8}"
        )
        print(hdr)
        print("-" * len(hdr))
        for disp, o0, o3, o4 in summary_rows:
            sp = o0["metrics"]["total_cycles"] / o4["metrics"]["total_cycles"]
            print(
                f"{disp:<16} | {o0['ort_cpu_ms']:>11.2f} | {o3['metrics']['sim_wall_ms']:>10.1f} | "
                f"{o4['metrics']['sim_wall_ms']:>10.1f} | {o0['metrics']['estimated_time_ms']:>10.3f} | "
                f"{o3['metrics']['estimated_time_ms']:>10.3f} | {o4['metrics']['estimated_time_ms']:>10.3f} | "
                f"{sp:>6.2f}x | {o4['accuracy']['cosine_sim']:>8.5f}"
            )
        print()
    else:
        run_benchmark(
            args.out_dir, args.opt, args.codegen, args.config,
            batch=args.batch, model=args.model, spatial=args.spatial, weights_mode=args.weights,
        )


if __name__ == "__main__":
    main()
