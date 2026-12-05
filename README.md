# MiniNPUCompiler

基于 **C++17 + LLVM/MLIR 23.1.4 + Python/NumPy**、参考 **TPU-MLIR** 三层架构实现的端侧 NPU AI 编译器与周期级性能仿真器，完整覆盖 **2D 矩阵乘（MLP / Inverted-Residual）** 与 **4D 视觉卷积网络（`Conv2D` / `MaxPool2D` / 4D 残差 / 大模型外置权重 / 空间 Overlap 与片上 Halo 行复用）**。

聚焦 **ONNX → Top 图层融合 → NPU 计算层 INT8 PTQ 与 2D/4D SRAM 感知 Tiling → NPU Command 指令层双缓冲异步 DMA 与 Halo 行复用 → 周期级双队列仿真 → ONNX Runtime 1.32.0 独立精度与耗时对齐** 的全链路工程闭环，支持一键运行四大网络（含 **TorchVision 官方 `VGG-11 Features`**）的 `O0 → O4` 逐级消融与自动化 CTest 回归。

![MiniNPUCompiler 三层 IR 架构与四大核心 Pass 编译流水线](docs/assets/01-compiler-pipeline.png)

---

## 1. 核心特性与四大基准网络

项目内置 4 个计算与访存特征互补的真实基准网络，全面验证 2D 与 4D 场景下的 SRAM 溢出分块、空间切缝 Overlap 消除、外置大权重与 INT8 量化精度：

| 基准网络 | 定位与计算特征 | 输入 / 峰值激活（相对 `128 KiB SRAM`） | 总计算量 / 权重 | 网络拓扑图 |
| --- | --- | --- | --- | --- |
| **`DeepResMLP`** | 2D 计算密集残差 MLP（5 层 Linear + Skip，15→7 Ops） | `X[64,128]` / 峰值 `128 KiB` (`1.0×`) | `19.4M MACs` / 内联 | [05-deep-res-mlp.png](docs/assets/05-deep-res-mlp.png) |
| **`MiniMobileNet`** | 2D 倒残差大空间溢出（3 组 Expand/Project，21→9 Ops） | `X[1024,64]` / 峰值 **`2.0 MiB` (`16×`)** | `276.8M MACs` / 内联 | [06-mini-mobilenet.png](docs/assets/06-mini-mobilenet.png) |
| **`MiniConvNet`** | 4D 全场景 Overlap 测试网（`5×5/s2`, `3×3/s1`, `3×3/s2`, `1×1`, `MaxPool`, 4D 残差 + 奇数尾块 `68→34→17→9`） | `X[1,3,68,68]` / 峰值 `289 KiB` (`2.3×`) | `33.0M MACs` / 内联 | [07-mini-convnet.png](docs/assets/07-mini-convnet.png) |
| **`VGG-11 Features`** | **TorchVision 官方骨干**（8×`Conv3×3+ReLU` + 5×`MaxPool2×2`，21→13 Ops） | `X[1,3,224,224]` / 峰值 **`12.25 MiB` (`98×`)** | **`7.5G MACs`** / **`35 MB→8.8 MB` 外置** | [08-vgg11-features.png](docs/assets/08-vgg11-features.png) |

---

## 2. 四大网络实测消融与 ONNX Runtime CPU 对照

目标硬件配置见 [configs/virtual-npu-v1.json](configs/virtual-npu-v1.json)（`500 MHz`、`128 KiB SRAM`、`16 GB/s DRAM`、`FP32 256 MACs/cyc`、`INT8 1024 MACs/cyc`、`Vec 64 lanes/cyc`）：

### 跨网络总览（ONNX Runtime 1.32.0 CPU vs 仿真器 vs 虚拟 NPU）

| 网络 | ORT CPU (ms) | Sim O4 (ms) | NPU O0 (ms) | NPU O3 FP32 (ms) | NPU O4 INT8 (ms) | O0→O4 加速比 | FP32 Max Err | INT8 精度 (vs ORT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`DeepResMLP`** | 0.07 | 2.7 | 1.764 | 0.216 | **0.064** | **27.60×** | `2.86e-6` | `cos=0.99958, top1=92%` |
| **`MiniMobileNet`** | 0.85 | 30.9 | 27.122 | 3.507 | **1.043** | **26.00×** | `3.34e-6` | `cos=0.99921, top1=95%` |
| **`MiniConvNet`** | 0.19 | 2.8 | 0.787 | 0.364 | **0.108** | **7.27×** | `3.34e-6` | `cos=0.99972, SQNR=32.5 dB` |
| **`VGG-11 Features`** | 16.83 | 287.6 | 98.585 | 63.195 | **16.075** | **6.13×** | `1.86e-5` | `cos=0.99931, SQNR=28.5 dB` |

### 4D 视觉网络逐级 Pass 消融明细

#### MiniConvNet（覆盖 `Overlap = 3 / 2 / 1 / 0` + 奇数尾块 + 4D 残差）

| 优化级别 | Total Cycles | NPU (ms) | 加速比 | DRAM (KB) | **Halo 冗余%** | SRAM Peak | Overlap% | MAC Util% | 精度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **O0 Baseline** (FP32, `16×16`, Sync) | 393,506 | 0.787 | 1.00× | 4,955.5 | 15.6% | 80.0 KB | 0.0% | 32.8% | `max_err=2.86e-6` |
| **O1 +Graph Fusion** (`--top-fuse`) | 286,916 | 0.574 | 1.37× | 3,831.2 | 15.6% | 80.0 KB | 0.0% | 45.0% | `max_err=2.86e-6` |
| **O2 +4D Tiling** (优先整行切 H) | 200,528 | 0.401 | 1.96× | 2,013.0 | 39.5% | 116.5 KB | 0.0% | 64.4% | `max_err=3.34e-6` |
| **O3 +Halo Reuse + Async DB** | 182,245 | 0.364 | 2.16× | 1,855.2 | **0.0%** | 125.2 KB | 20.7% | **70.9%** | `max_err=3.34e-6` |
| **O4 +INT8 PTQ** | **54,160** | **0.108** | **7.27×** | **538.7** | **0.0%** | 108.8 KB | 6.1% | 59.6% | `cos=0.99972 (32.5 dB)` |

#### VGG-11 Features（官方 8×Conv3×3 + 5×MaxPool，`98× SRAM` 溢出，MLIR 文本仅 `6.5 KB`）

| 优化级别 | Total Cycles | NPU (ms) | 加速比 | DRAM (KB) | **Halo 冗余%** | SRAM Peak | Overlap% | MAC Util% | 精度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **O0 Baseline** (FP32, `16×16`, Sync) | 49,292,520 | 98.585 | 1.00× | 498,809.4 | 16.9% | 80.0 KB | 0.0% | 59.3% | `max_err=1.91e-5` |
| **O1 +Graph Fusion** (`Conv+ReLU`) | 44,882,408 | 89.765 | 1.10× | 440,793.4 | 16.9% | 80.0 KB | 0.0% | 65.1% | `max_err=1.91e-5` |
| **O2 +4D Tiling** (WS / Stream-Ci) | 37,787,208 | 75.574 | 1.30× | 243,118.2 | 20.0% | 122.5 KB | 0.0% | 77.4% | `max_err=1.86e-5` |
| **O3 +Halo Reuse + Async DB** | 31,597,688 | 63.195 | 1.56× | 241,947.5 | 18.8% | 124.1 KB | **74.3%** | **92.5%** | `max_err=1.86e-5` |
| **O4 +INT8 PTQ** (`35M→8.8M`) | **8,037,631** | **16.075** | **6.13×** | **45,151.7** | 17.5% | 122.5 KB | 66.4% | 90.9% | `cos=0.99931 (28.5 dB)` |

---

## 3. 核心优化原理速览（2D MatMul + 4D Conv2D Overlap）

![Conv2D 空间切 H / 切 W 数学原理与片上 Halo 行复用](docs/assets/09-conv2d-overlap-math.png)

1. **Pass 1 · 图级算子融合（[TopFusion.cpp](lib/Transforms/TopFusion.cpp)）**：使用 `GreedyPatternRewriteDriver` + `PatternBenefit` 注册 6 条融合规则（含 `MatMul+Bias+ReLU`、`Conv2D+ReLU`、`Add+ReLU`），严格检查中间被吸收节点 `hasOneUse()` 并继承末端 `onnx.name`；在 VGG-11 上单靠 `Conv+ReLU` 融合即砍掉 **58 MiB** 中间激活 DRAM 流量。
2. **Pass 2 · 对称 INT8 PTQ 与外置大权重量化（[NPUQuantize.cpp](lib/Backend/NPUQuantize.cpp)）**：支持内联 `arith.constant` 与外置 `npu.weight` 双路径量化（VGG-11 `35 MB → 8.8 MB weights_i8.bin`，MLIR IR 文本始终保持 **`6.5 KB`** 不膨胀），`MaxPool2D` / `ReLU` Scale 保序透传，4D 残差 `Add` 双分支异 Scale 自动对齐，累加保持 `INT32`。
3. **Pass 3 · 2D MatMul + 4D Conv2D SRAM 感知 Tiling（[NPUTiling.cpp](lib/Backend/NPUTiling.cpp)）**：
   - **2D MatMul**：以最大化算术强度（AI）为目标自动搜索 `(Tm, Tn, Tk) = 64³` 并启用 `Pin-A`（Input-Stationary）驻留复用。
   - **4D Conv2D**：建立 **Cycle + Halo-Reuse 联合代价模型**，在 `128 KiB` 双缓冲预算下搜索最优 `(Th, Tw, Tco, Tci)` 与数据流模式——浅层大图优先**整行切 H（`Tw = Wo`）** 消除 W 维切缝和四角二次冗余，并启用 **Weight-Stationary + 片上 Halo 行复用**；深层大通道自动切至 **Stream-Ci 双缓冲**；INT8 下权重缩小 4× 自动触发 `Th` 翻倍（`MiniConvNet c2_out` 增 `3.5×`）与 `Stream-Ci → WS` 策略跃迁（`VGG-11 Conv3`）。
4. **Pass 4 · 物理内存规划、片上 Halo 行复用与双缓冲异步 DMA（[NPULowerToCmd.cpp](lib/Backend/NPULowerToCmd.cpp)）**：
   - 输出窗口精确反推输入坐标与硬件零填充裁剪（`pad_t / pad_b / pad_l / pad_r` 零 DRAM 搬运）；
   - **O3 片上 Halo Line-Buffer Reuse**：H 维相邻 Tile 的重叠行（`overlap_h = max(0, Kh - sh)`）通过 `npu.dma_load_3d(halo_src_sram, halo_rows)` 直接从上一块 Ping/Pong Bank 尾部拷贝至新 Bank 顶部，仅从 DRAM 异步预取增量新行，将 `MiniConvNet` 整网 Halo 冗余从 `39.5%` 彻底归零至 **`0.0%`**，并在 VGG-11 上实现 **74.3% DMA 掩盖率** 与 **92.5% MAC 利用率**！

---

## 4. 代码结构与配套深度学习文档

| 目录 / 文件 | 职责 |
| --- | --- |
| [include/Top/](include/Top) · [lib/Dialect/Top/](lib/Dialect/Top) | `top` 图层 Dialect（2D/4D `matmul / conv2d / maxpool2d / add / relu / weight`）与形状校验 |
| [include/NPU/](include/NPU) · [lib/Dialect/NPU/](lib/Dialect/NPU) | `npu` 计算层 + 指令层（含 3D DMA、`conv2d_tile`、`maxpool2d_tile`）与 [HardwareConfig.cpp](lib/Dialect/NPU/HardwareConfig.cpp) |
| [lib/Transforms/TopFusion.cpp](lib/Transforms/TopFusion.cpp) | Pass 1：图级算子融合（`--top-fuse`，6 条规则） |
| [lib/Conversion/TopToNPU.cpp](lib/Conversion/TopToNPU.cpp) | Dialect Conversion：`top` → `npu`（`--top-to-npu`） |
| [lib/Backend/NPUQuantize.cpp](lib/Backend/NPUQuantize.cpp) | Pass 2：对称 INT8 PTQ 与外置大权重量化（`--npu-quantize`） |
| [lib/Backend/NPUTiling.cpp](lib/Backend/NPUTiling.cpp) | Pass 3：2D MatMul AI 搜索 + 4D Conv2D Cycle/Halo 代价模型（`--npu-tiling`） |
| [lib/Backend/NPULowerToCmd.cpp](lib/Backend/NPULowerToCmd.cpp) | Pass 4：DRAM/SRAM 规划、Pin-A、Halo 行复用与双缓冲异步指令降级（`--npu-lower-to-cmd`） |
| [tools/mini-opt/](tools/mini-opt) · [tools/mini-npu-codegen/](tools/mini-npu-codegen) | MLIR 优化驱动与 `program.json` + `weights.bin`（含外置权重流式打包）代码生成器 |
| [python/frontend/](python/frontend) | `generate_network.py`（四大基准）、`onnx_importer.py`（外置权重支持）、`calibrate.py`（ORT CPU 校准与计时） |
| [python/sim/simulator.py](python/sim/simulator.py) | 零拷贝 NumPy + Implicit Im2Col `float64` BLAS 精确 INT8 仿真器（VGG-11 仅 `~287 ms`） |
| [python/e2e/benchmark.py](python/e2e/benchmark.py) | 一键四网 `O0→O4` 消融、ORT CPU 计时比对与逐层策略报告 |
| [test/](test) | 6 项 CTest 自动化回归（IR 校验 + Pass 单测 + 四网精度与周期单调断言） |

### 配套文档与全套高清架构图（10 张 SVG + 2× Retina PNG）

- **全景面试与源码教学指南**：[docs/interview_guide.md](docs/interview_guide.md)（含 2D MatMul + 4D Conv2D Overlap/Halo 教学、四网实测拆解与 22 题高频问答）
- **面试官高压模拟拷打题库**：[docs/interviewer_mock_qa.md](docs/interviewer_mock_qa.md)（24 题深度追问与反直觉指标拆解）
- **纵横交错深度复习计划**：[docs/review_plan.md](docs/review_plan.md)（7 大模块 + 7 个动手反证实验 + 费曼白板自测清单）
- **可视化教学图集（[docs/assets/](docs/assets/)）**：
  - 架构与 2D 机理：[01-compiler-pipeline.png](docs/assets/01-compiler-pipeline.png) · [02-sram-layout.png](docs/assets/02-sram-layout.png) · [03-dual-queue-sequence.png](docs/assets/03-dual-queue-sequence.png) · [04-crosscutting-themes.png](docs/assets/04-crosscutting-themes.png)
  - 四大基准拓扑图：[05-deep-res-mlp.png](docs/assets/05-deep-res-mlp.png) · [06-mini-mobilenet.png](docs/assets/06-mini-mobilenet.png) · [07-mini-convnet.png](docs/assets/07-mini-convnet.png) · [08-vgg11-features.png](docs/assets/08-vgg11-features.png)
  - 4D Conv2D 专项教学图：[09-conv2d-overlap-math.png](docs/assets/09-conv2d-overlap-math.png) · [10-conv2d-sram-layout.png](docs/assets/10-conv2d-sram-layout.png)

---

## 5. 快速构建、一键跑四网 Benchmark 与 CTest 回归

在 `AI-Compiler` 根目录运行（`.venv` 已预装 `numpy`、`onnx`、`onnxruntime`）：

```bash
# 1. 配置与编译 C++ 编译器 (mini-opt & mini-npu-codegen)
cmake -S code/MiniMLIRCompiler -B code/MiniMLIRCompiler/build -G Ninja \
  -DMLIR_DIR="$PWD/llvm-project/build/lib/cmake/mlir" \
  -DLLVM_DIR="$PWD/llvm-project/build/lib/cmake/llvm" \
  -DMINI_ONNX_PYTHON="$PWD/.venv/bin/python" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build code/MiniMLIRCompiler/build -j 6

# 2. 一键运行全部 4 个网络的 O0 -> O4 消融与 ONNX Runtime CPU 耗时/精度对比（约 12 秒）
.venv/bin/python code/MiniMLIRCompiler/python/e2e/benchmark.py --model all

# 也可单独跑任意网络：deep_res_mlp | mini_mobilenet | mini_convnet | vgg11_features
.venv/bin/python code/MiniMLIRCompiler/python/e2e/benchmark.py --model vgg11_features

# 3. 运行全部 6 项 CTest 回归（IR 校验 + Pass 单测 + 四网精度与 O0>O1>O2>O3>O4 单调断言）
ctest --test-dir code/MiniMLIRCompiler/build --output-on-failure -V
```

各阶段生成的中间 MLIR 文件（`01-top.mlir`、`02-fused.mlir`、`03-npu.mlir`、`03b-quantized.mlir`、`04-tiled.mlir`、`05-cmd.mlir`）保存在 `code/MiniMLIRCompiler/build/benchmark/<model>/O0..O4/`，可直接打开对照每一步 IR 变换（VGG-11 的 `01-top.mlir` 因外置权重仅 `6.5 KB`，可直接流畅阅读）。
