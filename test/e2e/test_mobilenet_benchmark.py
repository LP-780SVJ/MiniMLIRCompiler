"""E2E numerical accuracy (FP32 + INT8), SRAM budget, and tiling strategy regression for MiniMobileNet."""

import json
import sys
import tempfile
from pathlib import Path

MINI_OPT = Path(sys.argv[1])
CODEGEN = Path(sys.argv[2])
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from e2e.benchmark import run_benchmark


def main():
    hw_config = REPO_ROOT / "configs" / "virtual-npu-v1.json"
    hw = json.loads(hw_config.read_text(encoding="utf-8"))
    sram_bytes = int(hw["memory"]["sram_bytes"])

    with tempfile.TemporaryDirectory(prefix="mininpuc-mobilenet-test-") as td:
        td_path = Path(td)
        results = run_benchmark(
            td_path,
            MINI_OPT,
            CODEGEN,
            hw_config,
            model="mini_mobilenet",
            spatial=1024,
            quiet=False,
        )
        tiling_summary = json.loads((td_path / "tiling_summary.json").read_text(encoding="utf-8"))

    assert len(results) == 5
    o0, o1, o2, o3, o4 = results

    # 1. Numerical accuracy vs ONNX Runtime / NumPy reference
    for r in (o0, o1, o2, o3):
        err = r["accuracy"]["max_abs_err"]
        assert err < 1e-4, f"{r['level']} FP32 max_abs_err too large: {err}"
    assert o4["accuracy"]["cosine_sim"] > 0.995, f"INT8 cosine too low: {o4['accuracy']}"
    assert o4["accuracy"]["sqnr_db"] > 25.0, f"INT8 SQNR too low: {o4['accuracy']}"

    # 2. Strict monotonic cycle reduction across every optimization level
    cycles = [r["metrics"]["total_cycles"] for r in results]
    for i in range(4):
        assert cycles[i] > cycles[i + 1], (
            f"Expected {results[i]['level']} ({cycles[i]}) > "
            f"{results[i + 1]['level']} ({cycles[i + 1]})"
        )

    # 3. DRAM reduction (with >3x drop from Tiling O1->O2) & Double-Buffer overlap
    assert o0["metrics"]["dram_total_bytes"] > o1["metrics"]["dram_total_bytes"]
    assert o1["metrics"]["dram_total_bytes"] > 3.0 * o2["metrics"]["dram_total_bytes"], (
        f"Expected >3x DRAM reduction from tiling, got "
        f"{o1['metrics']['dram_total_bytes']} -> {o2['metrics']['dram_total_bytes']}"
    )
    assert o2["metrics"]["dram_total_bytes"] > o4["metrics"]["dram_total_bytes"]
    assert o3["metrics"]["overlap_pct"] > 30.0, f"Expected >30% DMA overlap, got {o3['metrics']['overlap_pct']}"

    # 4. Strict SRAM budget adherence across all optimization levels
    for r in results:
        peak = r["metrics"]["sram_peak_bytes"]
        assert peak <= sram_bytes, f"{r['level']} SRAM peak {peak} exceeds {sram_bytes}"

    # 5. Verify large SRAM-overflowing activations & tiling regime transitions
    max_overflow_x = max(row["input_a_sram_x"] for row in tiling_summary)
    assert max_overflow_x >= 16.0, f"Expected >=16x SRAM activation overflow, got {max_overflow_x:.1f}x"
    assert any(row["fp32_pin_a"] for row in tiling_summary), "Expected Pin-A on expand layers in FP32"
    assert any(
        (not row["fp32_pin_a"]) and row["fp32_use_db"] and row["int8_pin_a"]
        for row in tiling_summary
    ), "Expected FP32 streaming-DB -> INT8 Pin-A unlock transition on 512-channel projection layers"

    print("MiniMobileNet E2E accuracy, SRAM budget & tiling strategy regression passed!")


if __name__ == "__main__":
    main()
