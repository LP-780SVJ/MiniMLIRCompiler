# MiniNPUCompiler

基于 **C++17 + LLVM/MLIR 23.1.4 + Python/NumPy**、参考 **TPU-MLIR** 分层架构实现的精简端侧 NPU AI 编译器与周期级性能仿真器（核心源码 ~2,300 行）。

聚焦 **ONNX → MLIR 多层优化 → NPU Command IR → 虚拟 NPU 性能/功能仿真 → ONNX Runtime 精度对齐** 的端到端闭环，内置 4 个可独立开关的编译器优化 Pass，支持一键消融对比优化前后的延迟、DRAM 流量、DMA 掩盖率与算力利用率。

---

## 1. 整体架构（类 TPU-MLIR 三层 IR）

```text
ONNX 真实网络 (DeepResMLP: 5 层 Linear + Bias + ReLU + Residual Skip)
  │
  ├─► ONNX Runtime CPU ──► 独立黄金参考输出 + INT8 激活校准表 (calibration.json)
  │
  ▼ [python/frontend/onnx_importer.py]
Top Dialect (硬件无关计算图: top.matmul / top.add / top.relu)
  │  ── Pass 1 [图级优化] --top-fuse
  │       MatMul + Bias + ReLU → top.fused_matmul (带 hasOneUse 保护)
  │       Residual Add + ReLU  → top.fused_add_relu
  ▼ [Dialect Conversion] --top-to-npu
NPU Compute IR (硬件计算层: npu.matmul / npu.add / npu.relu / npu.quantize / npu.dequantize)
  │  ── Pass 2 [中端量化] --npu-quantize (对称 INT8 PTQ：权重静态量化 + 激活 Scale)
  │  ── Pass 3 [中端分块] --npu-tiling   (SRAM 感知最优分块 + Input-Stationary A 驻留复用)
  ▼ [Backend Lowering] --npu-lower-to-cmd
NPU Command IR (独立 MLIR 指令 Op: npu.zero / npu.dma_load / npu.matmul_tile / npu.vec_op / npu.wait / npu.dma_store)
  │  ── Pass 4 [后端调度] double-buffer=true (Ping-Pong 双缓冲 + 异步 DMA 预取与 WAIT 同步)
  ▼ [mini-npu-codegen]
program.json + weights.bin
  │
  ▼ [python/sim/simulator.py] (向量化 NumPy 功能仿真 + 双硬件队列周期模型)
数值精度比对 (FP32 Max Error / INT8 Cosine Sim & Top-1) + 性能报告 (Cycles / ms / DRAM / Overlap / MAC Util)
```

---

## 2. 实测性能消融结果（DeepResMLP, Batch=64）

目标硬件配置见 [configs/virtual-npu-v1.json](configs/virtual-npu-v1.json)（`500 MHz`、`128 KiB SRAM`、`16 GB/s DRAM`、`FP32 256 MACs/cycle`、`INT8 1024 MACs/cycle`、`64×64×64` 原生 Tile）：

| 优化级别 | Total Cycles | 预估耗时 (ms) | 加速比 | DRAM 流量 (KB) | DMA 掩盖率 | MAC 利用率 | 仿真耗时 (ms) | 数值精度 (vs ONNX Runtime) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **O0 Baseline** (FP32, `16³`, 同步) | 881,952 | 1.764 | 1.00× | 11,075.0 | 0.0% | 8.6% | 68.5 | `max_err = 3.34e-6` |
| **O1 +Graph Fusion** (`--top-fuse`) | 794,336 | 1.589 | 1.11× | 9,891.0 | 0.0% | 9.5% | 59.0 | `max_err = 3.34e-6` |
| **O2 +SRAM Tiling & Reuse** (`--npu-tiling`) | 155,672 | 0.311 | 5.67× | 2,292.8 | 0.0% | 48.7% | 1.8 | `max_err = 2.86e-6` |
| **O3 +Double-Buffer Async DMA** (`double-buffer=true`) | 107,896 | 0.216 | 8.17× | 2,292.8 | **60.8%** | **70.2%** | 2.0 | `max_err = 2.86e-6` |
| **O4 +INT8 Quantization** (`--npu-quantize`) | **31,960** | **0.064** | **27.60×** | **540.8** | 47.8% | 59.3% | 7.9 | `cos = 0.99958, top1 = 92%` |

### 4 个核心 Pass 优化原理速览

1. **图级算子融合（[TopFusion.cpp](lib/Transforms/TopFusion.cpp)）**：使用 `GreedyPatternRewriteDriver` + `PatternBenefit` 优先级匹配 `MatMul+Bias+ReLU` 和 `Residual Add+ReLU`，严格检查中间结果 `hasOneUse()`；消除中间激活的 DRAM 往返搬运，将 Bias 与 ReLU 合并到片上 Epilogue。
2. **SRAM 感知 Tiling 与片上复用（[NPUTiling.cpp](lib/Backend/NPUTiling.cpp)）**：读取硬件 `sram_bytes` 自动搜索计算访存比最优的 `(Tm, Tn, Tk)`（从 `16³` 提升至 `64³`），同时在 SRAM 容纳 `A` 行带时启用 **Input-Stationary 驻留复用**，跨 `N` Tile 跳过冗余 `DMA_LOAD`，DRAM 流量骤降 4.3×。
3. **双缓冲异步 DMA 软流水（[NPULowerToCmd.cpp](lib/Backend/NPULowerToCmd.cpp)）**：直接 Lower 成独立 MLIR 指令 Op；在 SRAM 中开辟 Ping-Pong 两套缓冲区，计算当前 `k` 块时异步预取 `k+1` 块并用 `npu.wait` 同步，在仿真器双队列时钟模型下隐藏 **60.8%** DMA 延迟。
4. **对称 INT8 量化（[NPUQuantize.cpp](lib/Backend/NPUQuantize.cpp)）**：在入口/出口自动插入 `npu.quantize` / `npu.dequantize`，权重静态量化为 `i8`，累加保持 `int32` 并在 Epilogue 完成 Bias/ReLU/Requant，DRAM 流量再降 4.2×、MAC 吞吐翻 4×，余弦相似度达 `0.99958`。

---

## 3. 代码结构

| 目录 / 文件 | 职责 |
| --- | --- |
| [include/Top/](include/Top) · [lib/Dialect/Top/](lib/Dialect/Top) | `top` 图层 Dialect 定义与 Shape/Broadcast 校验 |
| [include/NPU/](include/NPU) · [lib/Dialect/NPU/](lib/Dialect/NPU) | `npu` 计算层 + 指令层 Dialect 定义，以及 [HardwareConfig.cpp](lib/Dialect/NPU/HardwareConfig.cpp) |
| [lib/Transforms/TopFusion.cpp](lib/Transforms/TopFusion.cpp) | Pass 1：图级算子融合（`--top-fuse`） |
| [lib/Conversion/TopToNPU.cpp](lib/Conversion/TopToNPU.cpp) | Dialect Conversion：`top` → `npu`（`--top-to-npu`） |
| [lib/Backend/NPUQuantize.cpp](lib/Backend/NPUQuantize.cpp) | Pass 2：对称 INT8 PTQ 量化（`--npu-quantize`） |
| [lib/Backend/NPUTiling.cpp](lib/Backend/NPUTiling.cpp) | Pass 3：SRAM 感知最优分块与复用决策（`--npu-tiling`） |
| [lib/Backend/NPULowerToCmd.cpp](lib/Backend/NPULowerToCmd.cpp) | Pass 4：DRAM/SRAM 分配、Input-Stationary 缓存与双缓冲异步指令降级（`--npu-lower-to-cmd`） |
| [tools/mini-opt/mini-opt.cpp](tools/mini-opt/mini-opt.cpp) | MLIR 优化驱动工具 |
| [tools/mini-npu-codegen/mini-npu-codegen.cpp](tools/mini-npu-codegen/mini-npu-codegen.cpp) | 遍历 Command Op 导出 `program.json` 与 `weights.bin` |
| [python/frontend/](python/frontend) | `generate_network.py`、`onnx_importer.py`、`calibrate.py` |
| [python/sim/simulator.py](python/sim/simulator.py) | 向量化 NumPy 功能 + 双队列周期性能仿真器 |
| [python/e2e/benchmark.py](python/e2e/benchmark.py) | 一键编译、仿真、精度校验与 `O0→O4` 性能对比脚本 |
| [test/](test) | Dialect 校验、4 个 Pass 单测、端到端精度与性能单调回归测试 |

---

## 4. 快速构建、一键跑 Benchmark 与测试

在 `AI-Compiler` 根目录运行：

```bash
# 1. 配置与编译 C++ 编译器 (mini-opt & mini-npu-codegen)
PYTHONPATH=/private/tmp/mini-day28-deps cmake -S code/MiniMLIRCompiler -B code/MiniMLIRCompiler/build -G Ninja \
  -DMLIR_DIR="$PWD/llvm-project/build/lib/cmake/mlir" \
  -DLLVM_DIR="$PWD/llvm-project/build/lib/cmake/llvm" \
  -DMINI_ONNX_PYTHON="$PWD/.venv/bin/python" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build code/MiniMLIRCompiler/build -j 6

# 2. 一键运行 DeepResMLP 的 O0 -> O4 性能消融与精度验证（约 1 秒完成）
PYTHONPATH=/private/tmp/mini-day28-deps .venv/bin/python code/MiniMLIRCompiler/python/e2e/benchmark.py

# 3. 运行全部 CTest 回归（IR 单测 + FP32/INT8 精度 + O0>O1>O2>O3>O4 性能单调断言）
ctest --test-dir code/MiniMLIRCompiler/build --output-on-failure -V
```

各阶段生成的中间 MLIR 文件（`01-top.mlir`、`02-fused.mlir`、`03-npu.mlir`、`03b-quantized.mlir`、`04-tiled.mlir`、`05-cmd.mlir`）保存在 `code/MiniMLIRCompiler/build/benchmark/O0..O4/`，可直接打开对照每一步 IR 变换。
