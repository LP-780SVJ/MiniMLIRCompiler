"""E2E numerical accuracy (FP32 + INT8), SRAM budget, Halo reuse & O0->O4 regression for MiniConvNet & VGG-11 Features."""

import json
import sys
import tempfile
from pathlib import Path

MINI_OPT = Path(sys.argv[1])
CODEGEN = Path(sys.argv[2])
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from e2e.benchmark import run_benchmark


def _check_conv_model(model_name: str, hw_config: Path, sram_bytes: int, min_overflow_x: float, expect_zero_halo_o3: bool):
    with tempfile.TemporaryDirectory(prefix=f"mininpuc-{model_name}-") as td:
        td_path = Path(td)
        results = run_benchmark(
            td_path, MINI_OPT, CODEGEN, hw_config, model=model_name, quiet=False
        )
        tiling_summary = json.loads((td_path / "tiling_summary.json").read_text(encoding="utf-8"))

    assert len(results) == 5
    o0, o1, o2, o3, o4 = results

    # 1. Accuracy vs ONNX Runtime CPU
    for r in (o0, o1, o2, o3):
        err = r["accuracy"]["max_abs_err"]
        assert err < 1e-4, f"{model_name} {r['level']} FP32 max_abs_err too large: {err}"
    assert o4["accuracy"]["cosine_sim"] > 0.99, f"{model_name} INT8 cosine too low: {o4['accuracy']}"
    assert o4["accuracy"]["sqnr_db"] > 20.0, f"{model_name} INT8 SQNR too low: {o4['accuracy']}"

    # 2. Strict monotonic cycle reduction across every optimization level
    cycles = [r["metrics"]["total_cycles"] for r in results]
    for i in range(4):
        assert cycles[i] > cycles[i + 1], (
            f"{model_name}: expected {results[i]['level']} ({cycles[i]}) > "
            f"{results[i + 1]['level']} ({cycles[i + 1]})"
        )

    # 3. DRAM reduction & Halo line-buffer reuse verification
    assert o0["metrics"]["dram_total_bytes"] > o1["metrics"]["dram_total_bytes"]
    assert o1["metrics"]["dram_total_bytes"] > o2["metrics"]["dram_total_bytes"]
    assert o2["metrics"]["dram_total_bytes"] > o3["metrics"]["dram_total_bytes"], (
        f"{model_name}: expected Halo reuse in O3 to reduce DRAM vs O2"
    )
    assert o3["metrics"]["dram_total_bytes"] > o4["metrics"]["dram_total_bytes"]
    assert o3["metrics"]["halo_pct"] < o2["metrics"]["halo_pct"]
    if expect_zero_halo_o3:
        assert o3["metrics"]["halo_pct"] == 0.0, f"Expected 0.0% Halo in {model_name} O3, got {o3['metrics']['halo_pct']}"

    # 4. Strict SRAM budget adherence
    for r in results:
        peak = r["metrics"]["sram_peak_bytes"]
        assert peak <= sram_bytes, f"{model_name} {r['level']} SRAM peak {peak} > {sram_bytes}"

    # 5. Verify SRAM overflow & Halo reuse strategy triggered
    max_overflow_x = max(row["output_sram_x"] for row in tiling_summary)
    assert max_overflow_x >= min_overflow_x, f"{model_name}: overflow {max_overflow_x:.1f}x < {min_overflow_x}x"
    assert any(row["fp32_halo_reuse"] for row in tiling_summary), f"{model_name}: expected Halo reuse on Conv layer"


def main():
    hw_config = REPO_ROOT / "configs" / "virtual-npu-v1.json"
    hw = json.loads(hw_config.read_text(encoding="utf-8"))
    sram_bytes = int(hw["memory"]["sram_bytes"])

    _check_conv_model("mini_convnet", hw_config, sram_bytes, min_overflow_x=2.0, expect_zero_halo_o3=True)
    _check_conv_model("vgg11_features", hw_config, sram_bytes, min_overflow_x=90.0, expect_zero_halo_o3=False)
    print("MiniConvNet & VGG-11 Features E2E accuracy, Halo reuse & performance regression passed!")


if __name__ == "__main__":
    main()
