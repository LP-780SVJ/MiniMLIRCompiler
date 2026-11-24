"""Unit tests for all 4 compiler passes on MLIR IR."""

import json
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
    # Multi-use mm2 must remain unfused!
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

    # Naive vs Optimized tiling
    naive_ir = run_opt(npu_ir, [f"--pass-pipeline=builtin.module(func.func(npu-tiling{{config={HW_CONFIG} mode=naive}}))"])
    assert "tile_m = 16 : i64" in naive_ir and 'reuse_mode = "none"' in naive_ir, naive_ir

    opt_ir = run_opt(npu_ir, [f"--pass-pipeline=builtin.module(func.func(npu-tiling{{config={HW_CONFIG} mode=optimized}}))"])
    assert "tile_m = 64 : i64" in opt_ir and 'reuse_mode = "stationary_a"' in opt_ir, opt_ir

    # Sync vs Double-Buffer Command IR lowering
    sync_cmd = run_opt(opt_ir, [f"--pass-pipeline=builtin.module(func.func(npu-lower-to-cmd{{config={HW_CONFIG} double-buffer=false}}))"])
    assert '"npu.matmul_tile"' in sync_cmd and '"npu.wait"' not in sync_cmd, sync_cmd

    db_cmd = run_opt(opt_ir, [f"--pass-pipeline=builtin.module(func.func(npu-lower-to-cmd{{config={HW_CONFIG} double-buffer=true}}))"])
    assert '"npu.wait"' in db_cmd and "async_flag = true" in db_cmd, db_cmd

    # Quantize pass
    with tempfile.TemporaryDirectory() as td:
        calib = Path(td) / "calib.json"
        calib.write_text(json.dumps({"scales": {"X": 0.02, "Y": 0.05}}))
        q_ir = run_opt(npu_ir, [f"--pass-pipeline=builtin.module(func.func(npu-quantize{{calib={calib}}}))"])
        assert '"npu.quantize"' in q_ir and '"npu.dequantize"' in q_ir, q_ir
        assert "tensor<128x64xi8>" in q_ir and "tensor<64x64xi8>" in q_ir, q_ir


if __name__ == "__main__":
    test_fusion()
    test_top_to_npu_and_tiling()
    print("All IR pass unit tests passed.")
