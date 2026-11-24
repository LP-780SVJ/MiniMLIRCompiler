"""E2E numerical accuracy (FP32 + INT8) and O0->O4 performance monotonicity regression test."""

import sys
import tempfile
from pathlib import Path

MINI_OPT = Path(sys.argv[1])
CODEGEN = Path(sys.argv[2])
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from e2e.benchmark import run_benchmark


def main():
    with tempfile.TemporaryDirectory(prefix="mininpuc-test-") as td:
        results = run_benchmark(
            Path(td),
            MINI_OPT,
            CODEGEN,
            REPO_ROOT / "configs" / "virtual-npu-v1.json",
            batch=64,
            quiet=False,
        )

    assert len(results) == 5
    o0, o1, o2, o3, o4 = results

    # 1. Numerical accuracy vs ONNX Runtime / reference
    for r in (o0, o1, o2, o3):
        err = r["accuracy"]["max_abs_err"]
        assert err < 1e-4, f"{r['level']} FP32 max_abs_err too large: {err}"
    assert o4["accuracy"]["cosine_sim"] > 0.995, f"INT8 cosine too low: {o4['accuracy']}"
    assert o4["accuracy"]["sqnr_db"] > 25.0, f"INT8 SQNR too low: {o4['accuracy']}"

    # 2. Strict monotonic cycle reduction across every single optimization pass
    cycles = [r["metrics"]["total_cycles"] for r in results]
    for i in range(4):
        assert cycles[i] > cycles[i + 1], (
            f"Expected {results[i]['level']} ({cycles[i]}) > "
            f"{results[i+1]['level']} ({cycles[i+1]})"
        )

    # 3. DRAM reduction & Double-Buffer overlap verification
    assert o0["metrics"]["dram_total_bytes"] > o1["metrics"]["dram_total_bytes"]
    assert o1["metrics"]["dram_total_bytes"] > o2["metrics"]["dram_total_bytes"]
    assert o2["metrics"]["dram_total_bytes"] > o4["metrics"]["dram_total_bytes"]
    assert o3["metrics"]["overlap_pct"] > 30.0, f"Expected >30% DMA overlap, got {o3['metrics']['overlap_pct']}"

    # 4. Fast simulation wall time check
    assert o3["metrics"]["sim_wall_ms"] < 200.0, f"Simulator too slow: {o3['metrics']['sim_wall_ms']}ms"

    print("E2E accuracy & performance monotonicity regression passed!")


if __name__ == "__main__":
    main()
