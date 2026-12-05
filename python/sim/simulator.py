"""Fast vectorized NumPy Functional + Dual-Queue Cycle-Accurate NPU Simulator.

Supports both 2D MatMul/Vector programs (DeepResMLP, MiniMobileNet) and 4D NCHW Vision
programs (MiniConvNet, VGG-11 Features) with hardware zero-padding, Halo line-buffer reuse,
and bit-exact BLAS-accelerated INT8 accumulation.
"""

import json
import math
import time
from pathlib import Path

import numpy as np


def _view_2d(buf: np.ndarray, offset: int, rows: int, cols: int, stride_bytes: int, dtype) -> np.ndarray:
    itemsize = np.dtype(dtype).itemsize
    end = offset + (rows - 1) * stride_bytes + cols * itemsize
    return np.lib.stride_tricks.as_strided(
        buf[offset:end].view(dtype),
        shape=(rows, cols),
        strides=(stride_bytes, itemsize),
    )


def _view_compact(buf: np.ndarray, offset: int, shape: tuple[int, ...], dtype) -> np.ndarray:
    itemsize = np.dtype(dtype).itemsize
    nbytes = math.prod(shape) * itemsize
    return buf[offset : offset + nbytes].view(dtype).reshape(shape)


def simulate(program_dir: Path, inputs: dict[str, np.ndarray], hw_config_path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Execute compiled NPU program and return (outputs_dict, perf_metrics)."""
    t0 = time.perf_counter()

    prog = json.loads((program_dir / "program.json").read_text(encoding="utf-8"))
    weights_raw = (program_dir / "weights.bin").read_bytes()
    hw = json.loads(hw_config_path.read_text(encoding="utf-8"))

    clock_mhz = float(hw["clock_mhz"])
    fp32_macs = int(hw["compute"]["fp32_macs_per_cycle"])
    int8_macs = int(hw["compute"]["int8_macs_per_cycle"])
    vec_lanes = int(hw["compute"]["vec_lanes_per_cycle"])
    comp_setup = int(hw["compute"]["setup_cycles"])
    sram_bytes = int(hw["memory"]["sram_bytes"])
    dma_bytes_per_cycle = float(hw["memory"]["dram_bandwidth_gbps"]) * 1000.0 / clock_mhz
    dma_setup = int(hw["memory"]["dma_setup_cycles"])

    dram = np.zeros(max(int(prog["dram_total_bytes"]), 64), dtype=np.uint8)
    sram = np.zeros(sram_bytes, dtype=np.uint8)

    # Load weights and runtime inputs into DRAM.
    for w in prog["weights"]:
        off, sz, base = w["file_offset"], w["size_bytes"], w["dram_base"]
        dram[base : base + sz] = np.frombuffer(weights_raw, dtype=np.uint8, count=sz, offset=off)

    tensors_by_id = {t["id"]: t for t in prog["tensors"]}
    for inp in prog["inputs"]:
        t = tensors_by_id[inp["tensor_id"]]
        arr = np.ascontiguousarray(inputs[inp["name"]], dtype=np.float32 if t["elem_bytes"] == 4 else np.int8)
        dram[t["base"] : t["base"] + t["size_bytes"]] = arr.view(np.uint8).ravel()

    # Pre-bind 3D DRAM views for fast 4D/3D slicing.
    dram_3d_views: dict[tuple[int, int, int, int], np.ndarray] = {}

    def _get_dram_3d(tid: int, src_h: int, src_w: int, eb: int) -> np.ndarray:
        key = (tid, src_h, src_w, eb)
        v = dram_3d_views.get(key)
        if v is None:
            t = tensors_by_id[tid]
            dtype = np.float32 if eb == 4 else np.int8
            c_total = t["size_bytes"] // (src_h * src_w * eb)
            v = dram[t["base"] : t["base"] + t["size_bytes"]].view(dtype).reshape(c_total, src_h, src_w)
            dram_3d_views[key] = v
        return v

    # Dual-queue hardware clock model (DMA engine + Compute engine).
    dma_clock = 0
    compute_clock = 0
    event_ready: dict[int, int] = {}
    sram_read_done: dict[int, int] = {}

    total_dma_cycles = 0
    total_compute_cycles = 0
    dram_read_bytes = 0
    dram_write_bytes = 0
    conv_in_loaded_bytes = 0
    total_macs = 0
    total_int8_macs = 0

    for inst in prog["instructions"]:
        op = inst["opcode"]

        if op == "ZERO":
            addr = inst["sram_addr"]
            nbytes = inst["rows"] * inst["cols"] * inst["elem_bytes"]
            sram[addr : addr + nbytes] = 0

        elif op == "DMA_LOAD":
            rows, cols, eb = inst["rows"], inst["cols"], inst["elem_bytes"]
            dtype = np.float32 if eb == 4 else np.int8
            src = _view_2d(dram, inst["dram_offset"], rows, cols, inst["src_stride_bytes"], dtype)
            dst = _view_compact(sram, inst["sram_addr"], (rows, cols), dtype)
            dst[:] = src

            nbytes = rows * cols * eb
            dram_read_bytes += nbytes
            cyc = dma_setup + math.ceil(nbytes / dma_bytes_per_cycle)
            total_dma_cycles += cyc

            if inst["async"]:
                hazard_ready = sram_read_done.get(inst["sram_addr"], 0)
                start = max(dma_clock, hazard_ready)
                dma_clock = start + cyc
                event_ready[inst["event_id"]] = dma_clock
            else:
                start = max(dma_clock, compute_clock)
                dma_clock = compute_clock = start + cyc

        elif op == "DMA_STORE":
            rows, cols, eb = inst["rows"], inst["cols"], inst["elem_bytes"]
            dtype = np.float32 if eb == 4 else np.int8
            src = _view_compact(sram, inst["sram_addr"], (rows, cols), dtype)
            dst = _view_2d(dram, inst["dram_offset"], rows, cols, inst["dst_stride_bytes"], dtype)
            dst[:] = src

            nbytes = rows * cols * eb
            dram_write_bytes += nbytes
            cyc = dma_setup + math.ceil(nbytes / dma_bytes_per_cycle)
            total_dma_cycles += cyc

            start = max(dma_clock, compute_clock)
            dma_clock = compute_clock = start + cyc

        elif op == "DMA_LOAD_3D":
            c0, h0, w0 = inst["c_offset"], inst["h_offset"], inst["w_offset"]
            cs, hs, ws = inst["c_size"], inst["h_size"], inst["w_size"]
            dst_h, dst_w = inst["dst_h"], inst["dst_w"]
            pad_t, pad_l = inst["pad_top"], inst["pad_left"]
            dst_h_off = inst["dst_h_offset"]
            halo_src, halo_src_h, halo_rows = inst["halo_src_sram"], inst["halo_src_h"], inst["halo_rows"]
            eb = inst["elem_bytes"]
            dtype = np.float32 if eb == 4 else np.int8

            dst = _view_compact(sram, inst["sram_addr"], (cs, dst_h, dst_w), dtype)
            # Zero-fill padding borders (fast memset only when padding is present).
            if pad_t or inst["pad_bot"] or pad_l or inst["pad_right"]:
                dst.fill(0)

            # On-chip Halo Line-Buffer copy (zero DRAM bytes!).
            if halo_rows > 0 and halo_src >= 0:
                prev = _view_compact(sram, halo_src, (cs, halo_src_h, dst_w), dtype)
                dst[:, :halo_rows, :] = prev[:, halo_src_h - halo_rows : halo_src_h, :]

            # Fetch valid DRAM slice into target region.
            if hs > 0 and ws > 0:
                src = _get_dram_3d(inst["tensor_id"], inst["src_h"], inst["src_w"], eb)
                h_start = dst_h_off + pad_t
                dst[:, h_start : h_start + hs, pad_l : pad_l + ws] = src[c0 : c0 + cs, h0 : h0 + hs, w0 : w0 + ws]

            nbytes = cs * hs * ws * eb
            dram_read_bytes += nbytes
            if inst.get("role") == "conv_in":
                conv_in_loaded_bytes += nbytes
            cyc = (dma_setup + math.ceil(nbytes / dma_bytes_per_cycle)) if nbytes > 0 else 0
            total_dma_cycles += cyc

            if inst["async"]:
                hazard_ready = sram_read_done.get(inst["sram_addr"], 0)
                start = max(dma_clock, hazard_ready)
                dma_clock = start + cyc
                event_ready[inst["event_id"]] = dma_clock
            else:
                start = max(dma_clock, compute_clock)
                dma_clock = compute_clock = start + cyc

        elif op == "DMA_STORE_3D":
            c0, h0, w0 = inst["c_offset"], inst["h_offset"], inst["w_offset"]
            cs, hs, ws = inst["c_size"], inst["h_size"], inst["w_size"]
            eb = inst["elem_bytes"]
            dtype = np.float32 if eb == 4 else np.int8

            src = _view_compact(sram, inst["sram_addr"], (cs, hs, ws), dtype)
            dst = _get_dram_3d(inst["tensor_id"], inst["dst_h"], inst["dst_w"], eb)
            dst[c0 : c0 + cs, h0 : h0 + hs, w0 : w0 + ws] = src

            nbytes = cs * hs * ws * eb
            dram_write_bytes += nbytes
            cyc = dma_setup + math.ceil(nbytes / dma_bytes_per_cycle)
            total_dma_cycles += cyc

            start = max(dma_clock, compute_clock)
            dma_clock = compute_clock = start + cyc

        elif op == "WAIT":
            ev = inst["event_id"]
            if ev in event_ready:
                compute_clock = max(compute_clock, event_ready[ev])

        elif op == "MATMUL_TILE":
            m, n, k = inst["m"], inst["n"], inst["k"]
            is_int8 = inst["is_int8"]
            if is_int8:
                a = _view_compact(sram, inst["a_sram"], (m, k), np.int8)
                b = _view_compact(sram, inst["b_sram"], (k, n), np.int8)
                c = _view_compact(sram, inst["c_sram"], (m, n), np.int32)
                # Float64 BLAS is 100% bit-exact for int8*int8 sums up to 2^53 and ~50x faster than int32 matmul.
                c += (a.astype(np.float64) @ b.astype(np.float64)).astype(np.int32)
                if inst["is_last_k"]:
                    acc = c.astype(np.float32) * np.float32(inst["a_scale"] * inst["b_scale"])
                    if inst["bias_sram"] >= 0:
                        bias = _view_compact(sram, inst["bias_sram"], (1, n), np.float32)
                        acc = acc + bias
                    if inst["has_relu"]:
                        np.maximum(acc, 0.0, out=acc)
                    if inst["out_is_int8"]:
                        q = np.clip(np.rint(acc / np.float32(inst["out_scale"])), -127, 127).astype(np.int8)
                        _view_compact(sram, inst["out_sram"], (m, n), np.int8)[:] = q
                    else:
                        _view_compact(sram, inst["out_sram"], (m, n), np.float32)[:] = acc
                macs = m * n * k
                total_int8_macs += macs
                cyc = comp_setup + math.ceil(macs / int8_macs)
            else:
                a = _view_compact(sram, inst["a_sram"], (m, k), np.float32)
                b = _view_compact(sram, inst["b_sram"], (k, n), np.float32)
                c = _view_compact(sram, inst["c_sram"], (m, n), np.float32)
                c += a @ b
                if inst["is_last_k"]:
                    if inst["bias_sram"] >= 0:
                        bias = _view_compact(sram, inst["bias_sram"], (1, n), np.float32)
                        c += bias
                    if inst["has_relu"]:
                        np.maximum(c, 0.0, out=c)
                macs = m * n * k
                total_macs += macs
                cyc = comp_setup + math.ceil(macs / fp32_macs)

            compute_clock += cyc
            total_compute_cycles += cyc
            sram_read_done[inst["a_sram"]] = compute_clock
            sram_read_done[inst["b_sram"]] = compute_clock

        elif op == "CONV2D_TILE":
            ci, hi, wi = inst["ci"], inst["hi"], inst["wi"]
            co, ho, wo = inst["co"], inst["ho"], inst["wo"]
            kh, kw, sh, sw = inst["kh"], inst["kw"], inst["sh"], inst["sw"]
            is_int8 = inst["is_int8"]
            k_dim = ci * kh * kw
            hw_dim = ho * wo

            if is_int8:
                inp = _view_compact(sram, inst["in_sram"], (ci, hi, wi), np.int8)
                w = _view_compact(sram, inst["w_sram"], (co, k_dim), np.int8)
                c = _view_compact(sram, inst["c_sram"], (co, hw_dim), np.int32)
                if kh == 1 and kw == 1 and sh == 1 and sw == 1:
                    col = inp.reshape(ci, hw_dim)
                else:
                    win = np.lib.stride_tricks.sliding_window_view(inp, (kh, kw), axis=(1, 2))[:, ::sh, ::sw, :, :]
                    col = win.transpose(0, 3, 4, 1, 2).reshape(k_dim, hw_dim)
                c += (w.astype(np.float64) @ col.astype(np.float64)).astype(np.int32)
                if inst["is_last_ci"]:
                    acc = c.astype(np.float32) * np.float32(inst["in_scale"] * inst["w_scale"])
                    if inst["bias_sram"] >= 0:
                        bias = _view_compact(sram, inst["bias_sram"], (co, 1), np.float32)
                        acc = acc + bias
                    if inst["has_relu"]:
                        np.maximum(acc, 0.0, out=acc)
                    if inst["out_is_int8"]:
                        q = np.clip(np.rint(acc / np.float32(inst["out_scale"])), -127, 127).astype(np.int8)
                        _view_compact(sram, inst["out_sram"], (co, hw_dim), np.int8)[:] = q
                    else:
                        _view_compact(sram, inst["out_sram"], (co, hw_dim), np.float32)[:] = acc
                macs = co * hw_dim * k_dim
                total_int8_macs += macs
                cyc = comp_setup + math.ceil(macs / int8_macs)
            else:
                inp = _view_compact(sram, inst["in_sram"], (ci, hi, wi), np.float32)
                w = _view_compact(sram, inst["w_sram"], (co, k_dim), np.float32)
                c = _view_compact(sram, inst["c_sram"], (co, hw_dim), np.float32)
                if kh == 1 and kw == 1 and sh == 1 and sw == 1:
                    col = inp.reshape(ci, hw_dim)
                else:
                    win = np.lib.stride_tricks.sliding_window_view(inp, (kh, kw), axis=(1, 2))[:, ::sh, ::sw, :, :]
                    col = win.transpose(0, 3, 4, 1, 2).reshape(k_dim, hw_dim)
                c += w @ col
                if inst["is_last_ci"]:
                    if inst["bias_sram"] >= 0:
                        bias = _view_compact(sram, inst["bias_sram"], (co, 1), np.float32)
                        c += bias
                    if inst["has_relu"]:
                        np.maximum(c, 0.0, out=c)
                macs = co * hw_dim * k_dim
                total_macs += macs
                cyc = comp_setup + math.ceil(macs / fp32_macs)

            compute_clock += cyc
            total_compute_cycles += cyc
            sram_read_done[inst["in_sram"]] = compute_clock
            sram_read_done[inst["w_sram"]] = compute_clock

        elif op == "MAXPOOL2D_TILE":
            c, hi, wi = inst["c"], inst["hi"], inst["wi"]
            ho, wo = inst["ho"], inst["wo"]
            kh, kw, sh, sw = inst["kh"], inst["kw"], inst["sh"], inst["sw"]
            dtype = np.int8 if inst["is_int8"] else np.float32
            inp = _view_compact(sram, inst["in_sram"], (c, hi, wi), dtype)
            out = _view_compact(sram, inst["out_sram"], (c, ho, wo), dtype)
            win = np.lib.stride_tricks.sliding_window_view(inp, (kh, kw), axis=(1, 2))[:, ::sh, ::sw, :, :]
            out[:] = win.max(axis=(-2, -1))
            cyc = comp_setup + math.ceil((c * ho * wo * kh * kw) / vec_lanes)
            compute_clock += cyc
            total_compute_cycles += cyc

        elif op == "VEC_OP":
            kind = inst["op_kind"]
            rows, cols = inst["rows"], inst["cols"]
            is_int8 = inst["is_int8"]

            if kind == "add":
                if is_int8:
                    a = _view_compact(sram, inst["a_sram"], (rows, cols), np.int8).astype(np.float32) * np.float32(inst["a_scale"])
                    if inst["is_bias_1d"]:
                        b = _view_compact(sram, inst["b_sram"], (1, cols), np.float32)
                    else:
                        b = _view_compact(sram, inst["b_sram"], (rows, cols), np.int8).astype(np.float32) * np.float32(inst["b_scale"])
                    res = a + b
                    if inst["has_relu"]:
                        np.maximum(res, 0.0, out=res)
                    q = np.clip(np.rint(res / np.float32(inst["out_scale"])), -127, 127).astype(np.int8)
                    _view_compact(sram, inst["out_sram"], (rows, cols), np.int8)[:] = q
                else:
                    a = _view_compact(sram, inst["a_sram"], (rows, cols), np.float32)
                    b = _view_compact(sram, inst["b_sram"], (1 if inst["is_bias_1d"] else rows, cols), np.float32)
                    res = a + b
                    if inst["has_relu"]:
                        np.maximum(res, 0.0, out=res)
                    _view_compact(sram, inst["out_sram"], (rows, cols), np.float32)[:] = res

            elif kind == "relu":
                dtype = np.int8 if is_int8 else np.float32
                a = _view_compact(sram, inst["a_sram"], (rows, cols), dtype)
                out = _view_compact(sram, inst["out_sram"], (rows, cols), dtype)
                np.maximum(a, 0, out=out)

            elif kind == "quantize":
                a = _view_compact(sram, inst["a_sram"], (rows, cols), np.float32)
                q = np.clip(np.rint(a / np.float32(inst["out_scale"])), -127, 127).astype(np.int8)
                _view_compact(sram, inst["out_sram"], (rows, cols), np.int8)[:] = q

            elif kind == "dequantize":
                a = _view_compact(sram, inst["a_sram"], (rows, cols), np.int8)
                fp = a.astype(np.float32) * np.float32(inst["a_scale"])
                _view_compact(sram, inst["out_sram"], (rows, cols), np.float32)[:] = fp

            cyc = comp_setup + math.ceil((rows * cols) / vec_lanes)
            compute_clock += cyc
            total_compute_cycles += cyc

    # Collect outputs from DRAM preserving original N-D tensor shape.
    outputs: dict[str, np.ndarray] = {}
    for out_meta in prog["outputs"]:
        t = tensors_by_id[out_meta["tensor_id"]]
        dtype = np.float32 if t["elem_bytes"] == 4 else np.int8
        shape = tuple(t.get("shape", [t["rows"], t["cols"]]))
        outputs[out_meta["name"]] = _view_compact(dram, t["base"], shape, dtype).copy()

    total_cycles = max(dma_clock, compute_clock)
    overlap_cycles = max(0, (total_dma_cycles + total_compute_cycles) - total_cycles)
    ideal_mac_cycles = (total_macs / fp32_macs) + (total_int8_macs / int8_macs)
    mac_util_pct = (100.0 * ideal_mac_cycles / total_cycles) if total_cycles > 0 else 0.0

    conv_in_no_halo = int(prog.get("conv_in_no_halo_bytes", 0))
    halo_dram_bytes = max(0, conv_in_loaded_bytes - conv_in_no_halo) if conv_in_no_halo > 0 else 0
    halo_pct = (100.0 * halo_dram_bytes / conv_in_no_halo) if conv_in_no_halo > 0 else 0.0
    wall_ms = (time.perf_counter() - t0) * 1000.0

    metrics = {
        "total_cycles": total_cycles,
        "estimated_time_ms": total_cycles / (clock_mhz * 1000.0),
        "dma_cycles": total_dma_cycles,
        "compute_cycles": total_compute_cycles,
        "overlap_cycles": overlap_cycles,
        "overlap_pct": (100.0 * overlap_cycles / total_dma_cycles) if total_dma_cycles > 0 else 0.0,
        "dram_read_bytes": dram_read_bytes,
        "dram_write_bytes": dram_write_bytes,
        "dram_total_bytes": dram_read_bytes + dram_write_bytes,
        "conv_in_loaded_bytes": conv_in_loaded_bytes,
        "conv_in_no_halo_bytes": conv_in_no_halo,
        "halo_dram_bytes": halo_dram_bytes,
        "halo_pct": halo_pct,
        "sram_peak_bytes": int(prog["sram_peak_bytes"]),
        "instruction_count": len(prog["instructions"]),
        "mac_util_pct": mac_util_pct,
        "sim_wall_ms": wall_ms,
    }
    return outputs, metrics
