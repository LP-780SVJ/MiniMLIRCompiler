"""Unit tests for all 4 compiler passes on 2D MatMul and 4D Conv2D/MaxPool MLIR IR."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MINI_OPT = Path(sys.argv[1])
REPO_ROOT = Path(__file__).resolve().parents[2]
HW_CONFIG = REPO_ROOT / "configs" / "virtual-npu-v1.json"


def run_opt(mlir_text: str, args: list[str]) -> str:
    res = subprocess.run([str(MINI_OPT), *args], input=mlir_text, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"mini-opt failed ({args}):\n{res.stderr}")
    return res.stdout


def test_fusion():
    ir = (REPO_ROOT / "test" / "ir" / "fusion.mlir").read_text()
    out = run_opt(ir, ["--pass-pipeline=builtin.module(func.func(top-fuse))"])
    assert '"top.fused_matmul"' in out and "has_relu = true" in out, out
    assert '"top.fused_add_relu"' in out, out
    assert '"top.matmul"' in out and '"top.relu"' in out, out


def test_top_to_npu_and_tiling():
    ir = """
module {
  func.func @main(%x: tensor<64x128xf32> {onnx.name = "X"}) -> tensor<64x64xf32> {
    %w = arith.constant dense<0.1> : tensor<128x64xf32>
    %b = arith.constant dense<0.0> : tensor<64xf32>
    %0 = "top.matmul"(%x, %w) : (tensor<64x128xf32>, tensor<128x64xf32>) -> tensor<64x64xf32>
    %1 = "top.add"(%0, %b) : (tensor<64x64xf32>, tensor<64xf32>) -> tensor<64x64xf32>
    %2 = "top.relu"(%1) {onnx.name = "Y"} : (tensor<64x64xf32>) -> tensor<64x64xf32>
    return %2 : tensor<64x64xf32>
  }
}
"""
    npu_ir = run_opt(ir, ["--pass-pipeline=builtin.module(func.func(top-fuse),top-to-npu)"])
    assert "top." not in npu_ir, npu_ir
    assert '"npu.matmul"' in npu_ir and "has_relu = true" in npu_ir, npu_ir

    naive_ir = run_opt(npu_ir, [f"--pass-pipeline=builtin.module(func.func(npu-tiling{{config={HW_CONFIG} mode=naive}}))"])
    assert "tile_m = 16 : i64" in naive_ir and 'reuse_mode = "none"' in naive_ir, naive_ir

    opt_ir = run_opt(npu_ir, [f"--pass-pipeline=builtin.module(func.func(npu-tiling{{config={HW_CONFIG} mode=optimized}}))"])
    assert "tile_m = 64 : i64" in opt_ir and 'reuse_mode = "stationary_a"' in opt_ir, opt_ir

    sync_cmd = run_opt(opt_ir, [f"--pass-pipeline=builtin.module(func.func(npu-lower-to-cmd{{config={HW_CONFIG} double-buffer=false}}))"])
    assert '"npu.matmul_tile"' in sync_cmd and '"npu.wait"' not in sync_cmd, sync_cmd

    db_cmd = run_opt(opt_ir, [f"--pass-pipeline=builtin.module(func.func(npu-lower-to-cmd{{config={HW_CONFIG} double-buffer=true}}))"])
    assert '"npu.wait"' in db_cmd and "async_flag = true" in db_cmd, db_cmd

    with tempfile.TemporaryDirectory() as td:
        calib = Path(td) / "calib.json"
        calib.write_text(json.dumps({"scales": {"X": 0.02, "Y": 0.05}}))
        q_ir = run_opt(npu_ir, [f"--pass-pipeline=builtin.module(func.func(npu-quantize{{calib={calib}}}))"])
        assert '"npu.quantize"' in q_ir and '"npu.dequantize"' in q_ir, q_ir
        assert "tensor<128x64xi8>" in q_ir and "tensor<64x64xi8>" in q_ir, q_ir


def test_conv2d_maxpool_external_weights_and_halo():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # Create external FP32 weights for Conv3x3 (32x3x3x3) + bias (32)
        w_bytes = struct.pack("<" + "f" * (32 * 3 * 3 * 3), *([0.1] * (32 * 3 * 3 * 3)))
        b_bytes = struct.pack("<" + "f" * 32, *([0.0] * 32))
        w_file = td_path / "raw_weights.bin"
        w_file.write_bytes(w_bytes + b_bytes)

        ir = f"""
module {{
  func.func @main(%x: tensor<1x3x64x64xf32> {{onnx.name = "X"}}) -> tensor<1x32x32x32xf32> attributes {{top.weights_file = "{w_file}"}} {{
    %w = "top.weight"() <{{file_offset = 0 : i64, size_bytes = {len(w_bytes)} : i64}}> {{onnx.name = "w0"}} : () -> tensor<32x3x3x3xf32>
    %b = "top.weight"() <{{file_offset = {len(w_bytes)} : i64, size_bytes = {len(b_bytes)} : i64}}> {{onnx.name = "b0"}} : () -> tensor<32xf32>
    %c = "top.conv2d"(%x, %w, %b) <{{has_relu = false, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64}}> {{onnx.name = "c0"}} : (tensor<1x3x64x64xf32>, tensor<32x3x3x3xf32>, tensor<32xf32>) -> tensor<1x32x64x64xf32>
    %r = "top.relu"(%c) {{onnx.name = "r0"}} : (tensor<1x32x64x64xf32>) -> tensor<1x32x64x64xf32>
    %p = "top.maxpool2d"(%r) <{{kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64}}> {{onnx.name = "Y"}} : (tensor<1x32x64x64xf32>) -> tensor<1x32x32x32xf32>
    return %p : tensor<1x32x32x32xf32>
  }}
}}
"""
        # 1. Conv+ReLU fusion & Top->NPU conversion
        npu_ir = run_opt(ir, ["--pass-pipeline=builtin.module(func.func(top-fuse),top-to-npu)"])
        assert "top." not in npu_ir and '"npu.conv2d"' in npu_ir and "has_relu = true" in npu_ir, npu_ir
        assert '"npu.weight"' in npu_ir and '"npu.maxpool2d"' in npu_ir, npu_ir

        # 2. 4D Tiling selects H-first full-width with Halo reuse
        opt_ir = run_opt(npu_ir, [f"--pass-pipeline=builtin.module(func.func(npu-tiling{{config={HW_CONFIG} mode=optimized}}))"])
        assert 'reuse_mode = "weight_stationary_halo"' in opt_ir and "tile_w = 64 : i64" in opt_ir, opt_ir

        # 3. Double-buffer lowering emits Halo line-buffer reuse (halo_rows = 2) + async DMA + wait
        cmd_ir = run_opt(opt_ir, [f"--pass-pipeline=builtin.module(func.func(npu-lower-to-cmd{{config={HW_CONFIG} double-buffer=true}}))"])
        assert '"npu.conv2d_tile"' in cmd_ir and '"npu.maxpool2d_tile"' in cmd_ir, cmd_ir
        assert "halo_rows = 2 : i64" in cmd_ir and '"npu.wait"' in cmd_ir, cmd_ir

        # 4. External weight quantization produces INT8 npu.weight + weights_i8.bin
        calib = td_path / "calib.json"
        calib.write_text(json.dumps({"scales": {"X": 0.02, "r0": 0.05, "Y": 0.05}}))
        qw = td_path / "weights_i8.bin"
        q_ir = run_opt(npu_ir, [f"--pass-pipeline=builtin.module(func.func(npu-quantize{{calib={calib} qweights={qw}}}))"])
        assert qw.exists() and "tensor<32x3x3x3xi8>" in q_ir and '"npu.dequantize"' in q_ir, q_ir


if __name__ == "__main__":
    test_fusion()
    test_top_to_npu_and_tiling()
    test_conv2d_maxpool_external_weights_and_halo()
    print("All IR pass unit tests passed.")
