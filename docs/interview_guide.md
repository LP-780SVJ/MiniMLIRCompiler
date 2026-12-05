# MiniNPUCompiler 面试全景指南：代码走读、2D/4D Tiling 教学、四模型性能拆解与深挖 Q&A

本文档面向 AI 编译器 / NPU 编译器岗位面试，围绕项目中的 **4 个核心优化 Pass**、**2D MatMul 与 4D Conv2D 空间 Overlap/Halo 复用原理**、**双硬件队列周期性能模型**，以及 **`DeepResMLP` + `MiniMobileNet` + `MiniConvNet` + 官方 `VGG-11 Features` 四大基准实测数据（含 ONNX Runtime 1.32.0 CPU 对照）**，按「全局认知 → 逐行代码走读 → 4D Conv2D Tiling 与 Overlap 专项教学 → 双队列仿真模型 → 四模型实测反推 → 22 题高频深挖问答」六个部分整理。

---

## 一、全局认知与面试项目介绍话术

### 1. 一张图看懂整个编译器的数据流

![MiniNPUCompiler 三层 IR 架构与四大核心 Pass 编译流水线](assets/01-compiler-pipeline.png)

> 架构图文件：[01-compiler-pipeline.png](assets/01-compiler-pipeline.png) · 矢量原图：[01-compiler-pipeline.svg](assets/01-compiler-pipeline.svg)

### 2. 1 分钟面试自我介绍（电梯演讲版）

> 我基于 **C++17 + LLVM/MLIR 23 + Python/NumPy**，参考 **TPU-MLIR** 的三层 IR 分层思想，从零实现了一个端侧 NPU 编译器与周期级性能仿真器（`MiniNPUCompiler`），完整打通了 **2D 矩阵乘** 与 **4D 视觉卷积（`Conv2D` / `MaxPool2D` / 4D 残差 / 外置大权重）** 的端到端编译闭环。
>
> 整个流水线覆盖 **ONNX 导入 → Top 图级算子融合 → NPU 计算层对称 INT8 PTQ 与 SRAM 感知 Tiling → Command 指令层双缓冲异步 DMA 与片上 Halo 行复用 → 二进制打包 → 周期级仿真与 ONNX Runtime 1.32.0 精度/耗时对齐**。
>
> 为了验证不同访存与计算特征，我构建了 4 个互补基准网络：2D 侧的 **`DeepResMLP`** 与 **`MiniMobileNet`**（峰值 `2.0 MiB = 16× SRAM`），以及 4D 视觉侧的 **`MiniConvNet`**（全场景覆盖 `Overlap = 3/2/1/0` 与奇数尾块）和 **TorchVision 官方 `VGG-11 Features`**（`1×3×224×224 → 1×512×7×7`，`7.5G MACs`，峰值激活 **`12.25 MiB = 98× SRAM`**，权重 `35 MB → 8.8 MB` 外置管理、MLIR IR 文本仅 `6.5 KB`）。在 `O0 → O4` 逐级消融下，2D 网络取得 **26.0×~27.6×** 加速，4D 视觉网络取得 **6.13×~7.27×** 加速（`MiniConvNet` 开启 O3 片上 Halo 行复用后整网 Halo 冗余归零至 **`0.0%`**，`VGG-11` 达到 **74.3% DMA 掩盖率** 与 **92.5% MAC 利用率**），四网 FP32 误差均 `< 2e-5`、INT8 余弦相似度全部 **`> 0.999`**。

### 3. 3 分钟深度展开结构（按「为什么分层 → 4 个 Pass 干了啥 → 怎么验证」讲）

1. **为什么采用类 TPU-MLIR 三层 IR？**
   - **Top Dialect**（[TopOps.td](../include/Top/TopOps.td)）：纯数学语义、硬件无关，统一承载 2D/4D 算子（`top.matmul` / `conv2d` / `maxpool2d` / `add` / `relu` / `weight`），只做图级融合与形状校验，不掺杂地址、分块或硬件细节。
   - **NPU Compute IR**（[NPUOps.td](../include/NPU/NPUOps.td)）：保持 Tensor SSA 语义，开始感知目标硬件——挂载量化 Scale（`lhs_scale/rhs_scale/out_scale`）、2D/4D 分块属性（`tile_m/n/k` 或 `tile_h/w/co/ci`）与数据流复用模式（`stationary_a` / `ws_halo_reuse` / `stream_ci`）。
   - **NPU Command IR**（[NPUOps.td](../include/NPU/NPUOps.td)）：剥离 Tensor SSA，降级为带物理 DRAM/SRAM 偏移、3D 硬件补零、片上 Halo 复用源地址和异步 `event_id` 的独立 MLIR 指令 Op（`npu.zero` / `dma_load` / `dma_load_3d` / `matmul_tile` / `conv2d_tile` / `maxpool2d_tile` / `vec_op` / `wait` / `dma_store` / `dma_store_3d`），由 [mini-npu-codegen.cpp](../tools/mini-npu-codegen/mini-npu-codegen.cpp) 线性遍历打包导出。
2. **4 个核心优化 Pass 各自解决什么瓶颈？**（对应 `O0 → O1 → O2 → O3 → O4` 逐级消融）
   - `O0 → O1`：**图级融合**消除中间激活的 DRAM 往返搬运（`MatMul+Bias+ReLU`、`Conv2D+ReLU`、`Add+ReLU` 合进片上 Epilogue；VGG-11 单靠 `Conv+ReLU` 即砍掉 **58 MiB** 激活流量）；
   - `O1 → O2`：**2D/4D SRAM 感知 Tiling**大幅提升计算访存比——2D 搜出 `64³ + Pin-A` 使 Tile 数降 **64×**；4D 通过 Cycle+Halo 代价模型优先**整行切 H（`Tw = Wo`）**消灭 W 维切缝与四角重复搬运，并自适应选择 **Weight-Stationary** 或 **Stream-Ci**；
   - `O2 → O3`：**Ping-Pong 双缓冲 + 片上 Halo 行复用**隐藏 DMA 延迟——4D 侧相邻 H 块的切缝重叠行直接从上一块片上 Bank 尾部拷贝（`0 DRAM Bytes`），将 `MiniConvNet` Halo 冗余从 `39.5%` 压至 **`0.0%`**，在 VGG-11 上掩盖 **74.3%** DMA 延迟、推高 MAC 利用率至 **92.5%**；
   - `O3 → O4`：**对称 INT8 PTQ 量化**让 MAC 吞吐翻 **4×**、DRAM 流量再降 **4×+**，并在 128 KiB SRAM 下自动触发**策略跃迁**：2D `MiniMobileNet` 512 通道解锁 `Pin-A`，4D `MiniConvNet c2_out` `Th` 扩大 `3.5×`，`VGG-11 Conv3` 直接从 `Stream-Ci` 解锁 `Weight-Stationary`！
3. **如何保证编译正确性与性能可信度？**
   - 独立参考对齐：四网全部与 **ONNX Runtime 1.32.0 CPU** 比对精度与真实 CPU 耗时（FP32 `max_abs_err <= 1.86e-5`，INT8 `cos >= 0.99931`、`SQNR = 28.5~32.5 dB`）。
   - 自动化 CTest 6/6 回归：严格断言四网全部满足 `O0 > O1 > O2 > O3 > O4` 周期单调递减与 `sram_peak_bytes <= 131072`。

---

## 二、4 个核心 Pass 与 IR 衔接代码走读（2D + 4D 统一视角）

### Pass 1：图级算子融合（`--top-fuse`）

- **源码**：[TopFusion.cpp](../lib/Transforms/TopFusion.cpp)
- **驱动机制**：使用 MLIR `GreedyPatternRewriteDriver` 注册 **6 条** `OpRewritePattern`，通过 **`PatternBenefit`（优先级权重 4 → 3 → 2 → 1）** 解决模式冲突：

| 优先级 (`benefit`) | 模式名 | 匹配链 | 改写目标 | 关键代码行 |
| :---: | --- | --- | --- | --- |
| `4` | `FuseMatMulBiasRelu` | `MatMul → Add(1D Bias) → ReLU` | `top.fused_matmul(bias, has_relu=true)` | [TopFusion.cpp#L25-L46](../lib/Transforms/TopFusion.cpp#L25-L46) |
| `3` | `FuseMatMulBias` | `MatMul → Add(1D Bias)` | `top.fused_matmul(bias, has_relu=false)` | [TopFusion.cpp#L49-L68](../lib/Transforms/TopFusion.cpp#L49-L68) |
| `2` | `FuseFusedMatMulRelu` | `FusedMatMul(no relu) → ReLU` | `top.fused_matmul(bias, has_relu=true)` | [TopFusion.cpp#L71-L89](../lib/Transforms/TopFusion.cpp#L71-L89) |
| `2` | `FuseMatMulRelu` | `MatMul → ReLU` | `top.fused_matmul(no bias, has_relu=true)` | [TopFusion.cpp#L92-L109](../lib/Transforms/TopFusion.cpp#L92-L109) |
| `2` | `FuseConvRelu` | `Conv2D(has_relu=false) → ReLU` | `top.conv2d(has_relu=true)` | [TopFusion.cpp#L131-L152](../lib/Transforms/TopFusion.cpp#L131-L152) |
| `1` | `FuseAddRelu` | `Add(2D/4D Residual) → ReLU` | `top.fused_add_relu` | [TopFusion.cpp#L112-L128](../lib/Transforms/TopFusion.cpp#L112-L128) |

- **面试必讲的 3 个工程细节**：
  1. **`hasOneUse()` 安全保护**：只检查**被吸收的中间节点**（`mm`、`add`、`conv`）是否单消费者，允许融合链末端的 `relu` 被多处引用（如 `MiniMobileNet` 的 `b2_out`、`MiniConvNet` 的 `pool1_out` 残差分支）。
  2. **1D Bias vs 2D/4D Residual 区分**：`is1DBias(add.getRhs())` 检查 `rank == 1`，让 `MatMul + Bias` 走 `FusedMatMul`，而 2D/4D 残差 `Add + ReLU` 统一走 `FusedAddRelu`。
  3. **`preserveOnnxName(relu, fused)`**：融合后必须继承**末端 `relu`** 的 `onnx.name`（非负截断后的真实激活范围），确保后端 INT8 查 `calibration.json` 命中正确的输出 Scale。

> **衔接桥梁：`--top-to-npu`（[TopToNPU.cpp](../lib/Conversion/TopToNPU.cpp)）**
> 使用 MLIR 标准 `DialectConversion`（`applyFullConversion`），将整个 `top` Dialect 标记为 Illegal，统一收敛为 `npu.matmul` / `npu.conv2d` / `npu.maxpool2d` / `npu.add` / `npu.relu` / `npu.weight`。

---

### Pass 2：对称 INT8 PTQ 与外置大权重量化（`--npu-quantize`）

- **源码**：[NPUQuantize.cpp](../lib/Backend/NPUQuantize.cpp) + [calibrate.py](../python/frontend/calibrate.py) + [onnx_importer.py](../python/frontend/onnx_importer.py)
- **量化数学公式（Per-Tensor 对称量化，`zero_point = 0`）**：
  $$s = \max\left(\frac{\max |X|}{127},\ 10^{-8}\right), \qquad q = \text{clip}\left(\text{round}\left(\frac{x}{s}\right),\ -127,\ 127\right)$$
  矩阵乘 / 卷积累加与 Epilogue 还原公式：
  $$C_{\text{int32}} = \sum A_{\text{int8}} \cdot W_{\text{int8}}, \qquad Y_{\text{fp32}} = \text{ReLU}\!\left(C_{\text{int32}} \cdot (s_A \cdot s_W) + \text{bias}_{\text{fp32}}\right), \qquad Y_{\text{int8}} = \text{clip}\!\left(\text{round}\!\left(\frac{Y_{\text{fp32}}}{s_{\text{out}}}\right), -127, 127\right)$$
- **大权重外置机制（专为 VGG-11 等真实大模型设计）**：
  - 早期小网络把权重编码为十六进制 `arith.constant dense<"0x...">` 内联在 MLIR 文本里；但 VGG-11 Features 权重高达 **35 MB**，如果内联成十六进制文本会膨胀为 **~70 MB**，导致 `mini-opt` 在每个 Pass 反复解析、序列化耗时飙升！
  - 因此 [onnx_importer.py](../python/frontend/onnx_importer.py) 对总权重超过 `1 MiB` 的网络自动启用**外置二进制权重**：将原始 FP32 权重写入 `raw_weights.bin`，在 IR 中生成轻量的 `top.weight {offset, nbytes}` → `npu.weight`。结果 **VGG-11 的整个 MLIR 文本始终只有 `6.5 KB`**！
  - 在 `--npu-quantize` 中，[quantizeExternalWeight](../lib/Backend/NPUQuantize.cpp#L86) 直接流式读取 `raw_weights.bin` 切片、离线量化为 `int8` 并写入 `weights_i8.bin`（**`35 MB → 8.8 MB`**），更新 `npu.weight` 的偏移和类型，全程零文本膨胀！
- **4D 视觉算子量化规则**：
  - `npu.conv2d`：输入/权重 `i8`、Bias 保持 `f32`、累加器严格 `i32`（4 字节防溢出），硬件零填充的 `0.0f` 在对称量化下精确对应整数 `0`（零补偿开销！）；
  - `npu.maxpool2d` 与 `npu.relu`：因为对称量化严格单调保序（$\max(q_i) = \text{quant}(\max(x_i))$），**无需反量化，直接对 `int8` 求最大值并透传 Scale**！
  - 4D 残差 `npu.add`：在后端扁平化为 2D `[C*H, W]` 复用 `npu.vec_op`，按各自 `lhs_scale / rhs_scale` 反量化相加后再按 `out_scale` 重定量化。

---

### Pass 3A & 4A：2D MatMul 的 SRAM 感知 Tiling、Pin-A 与双缓冲调度

- **源码**：[NPUTiling.cpp#L34-L80](../lib/Backend/NPUTiling.cpp#L34-L80) · [NPULowerToCmd.cpp](../lib/Backend/NPULowerToCmd.cpp)
- **Roofline 与算术强度（AI）目标函数**：
  - 硬件拐点（`virtual-npu-v1.json`: `500 MHz`, `16 GB/s DRAM = 32 B/cyc`, FP32 `256 MACs/cyc` = `128 GMAC/s`, INT8 `1024 MACs/cyc` = `512 GMAC/s`）：
    - FP32 拐点：`128 / 16 = 8 MACs/Byte`；INT8 拐点：`512 / 16 = 32 MACs/Byte`。
  - 双缓冲预留约束（防止中端选太大导致后端双缓冲放不下）：
    $$\text{footprint} = \text{align}(T_m T_n \cdot 4) + \text{align}(T_n \cdot 4) + 2 \cdot \big(\text{align}(T_m T_k \cdot e) + \text{align}(T_k T_n \cdot e)\big) \le 128\text{ KiB}$$
  - 打分函数：$\text{AI} = \frac{T_m T_n T_k}{(T_m T_k + T_k T_n) \cdot e}$，$\text{score} = \text{AI} \times 10^6 + T_m T_n T_k$。`16³`（AI=2）→ `64³`（AI=8）带来 **4× 访存效率 + 64× 启动延迟摊薄**。
- **2D SRAM 布局与 `Pin-A` 动态决策**：

![128 KiB 片上 SRAM 静态布局与三种典型场景对比](assets/02-sram-layout.png)

> 布局图文件：[02-sram-layout.png](assets/02-sram-layout.png) · 矢量原图：[02-sram-layout.svg](assets/02-sram-layout.svg)

- **双缓冲异步 DMA 软流水模板（白板必背）**：
```text
1. Prologue:  currEvs = issuePrefetch(k = 0)        // 异步 DMA_LOAD(A0/B0 -> Bank 0, ev0)
2. Main Loop: for k = 0 .. numK - 1:
                WAIT(currEvs)                       // 等当前块 Bank (k&1) 搬运就绪 (RAW 保护)
                if k + 1 < numK:
                  nextEvs = issuePrefetch(k + 1)    // 立刻向另一个 Bank ((k+1)&1) 异步预取！
                MATMUL_TILE(Bank (k&1))             // 计算当前块 —— 与 k+1 的 DMA 后台并行！
                currEvs = nextEvs
3. Epilogue:  DMA_STORE(C -> DRAM)                  // k==numK-1 已完成 Bias/ReLU/Requant
```

---

## 三、专题深讲：4D Conv2D Tiling 设计、空间 Overlap 数学原理与片上 Halo 行复用

> 这是 AI 编译器面试中**最能拉开差距的硬核模块**。矩阵乘切分 `(M, N, K)` 彼此独立、没有任何元素重叠；但 `Conv2D` 的滑动窗口感受野导致**在空间维 `H / W` 切分时，相邻两个输出块在输入特征图上必然产生 Overlap（Halo）重叠区**！下面对照两张教学图彻底讲透数学推导、SRAM 规划与 O3 零重读消除方案。

### 1. 数学原理：输出反推输入、硬件补零、H+W 四角冗余与 O3 Halo 行复用

![Conv2D 空间切 H / 切 W 数学原理与片上 Halo 行复用](assets/09-conv2d-overlap-math.png)

> 教学图文件：[09-conv2d-overlap-math.png](assets/09-conv2d-overlap-math.png) · 矢量原图：[09-conv2d-overlap-math.svg](assets/09-conv2d-overlap-math.svg)

#### (1) 从输出 Tile 反推输入窗口的精确公式（对应 [NPULowerToCmd.cpp](../lib/Backend/NPULowerToCmd.cpp)）
设输入特征图尺寸为 `[Ci, Hi, Wi]`，卷积核 `(Kh, Kw)`，步长 `(sh, sw)`，填充 `(ph, pw)`。当我们在输出特征图 `[Co, Ho, Wo]` 上切出一个半开区间输出块 **`H ∈ [h0, h1)`、`W ∈ [w0, w1)`** 时，反推所需输入行区间分三步（W 维完全对称）：

1. **逻辑输入区间（含虚拟 Padding 坐标，可能 `< 0` 或 `> Hi`）**：
   $$h_{\text{raw0}} = h_0 \cdot s_h - p_h, \qquad h_{\text{raw1}} = (h_1 - 1) \cdot s_h + K_h - p_h$$
   总逻辑窗口高度（含补零行）：$H_{\text{need}} = h_{\text{raw1}} - h_{\text{raw0}} = (h_1 - h_0 - 1) \cdot s_h + K_h$。
2. **裁剪到真实 DRAM 合法范围（不越界读脏数据）**：
   $$h_{\text{in0}} = \max(0,\ h_{\text{raw0}}), \qquad h_{\text{in1}} = \min(H_i,\ h_{\text{raw1}})$$
   实际从 DRAM 搬运的行数仅为 $h_{\text{in1}} - h_{\text{in0}}$。
3. **片上硬件自动零填充（0 DRAM 流量！）**：
   $$\text{pad}_t = \max(0,\ -h_{\text{raw0}}), \qquad \text{pad}_b = \max(0,\ h_{\text{raw1}} - H_i)$$
   由 `npu.dma_load_3d` 在写入 SRAM 目标缓冲时直接在顶部/底部/左侧/右侧填零，后续 `npu.conv2d_tile` 在片上 SRAM 中看到的已经是完整补零后的连续窗口，直接执行 `pad=0` 的纯有效卷积即可！

#### (2) 相邻输出块之间的空间 Overlap（Halo）精确推导
考虑 H 维相邻的两块：Tile 0 输出 `[h0, h1)`，Tile 1 输出 `[h1, h2)`。
- Tile 0 需要的逻辑输入上界：$h_{\text{raw1}}^{(0)} = (h_1 - 1) \cdot s_h + K_h - p_h$
- Tile 1 需要的逻辑输入下界：$h_{\text{raw0}}^{(1)} = h_1 \cdot s_h - p_h$
- 两者相减，**切缝处的重叠行数**为：
  $$\text{overlap}_h = \max\!\left(0,\ h_{\text{raw1}}^{(0)} - h_{\text{raw0}}^{(1)}\right) = \max(0,\ K_h - s_h)$$
  *(推广：当存在扩张率 dilation $d_h$ 时，等效核宽 $K_h^{\text{eff}} = (K_h - 1)\cdot d_h + 1$，故 $\text{overlap}_h = \max(0,\ (K_h - 1)d_h + 1 - s_h)$。)*

对照本项目 `MiniConvNet` 全场景验证的 4 种典型算子：
- **`5×5 / s=2`（`stem`）**：$\text{overlap} = 5 - 2 = 3$ 行；
- **`3×3 / s=1`（`conv2` / `res_3x3` / VGG-11 全部 8 层）**：$\text{overlap} = 3 - 1 = 2$ 行；
- **`3×3 / s=2`（`down_s2`）**：$\text{overlap} = 3 - 2 = 1$ 行；
- **`1×1 / s=1`（`res_1x1` / `head`）或 `MaxPool 2×2 / s=2`**：$\text{overlap} = 0$ 行（零重叠！）。

> **高频易错点**：整张图最外圈的 `pad_top / pad_bot` 不会造成切缝重读！只有**内部相邻 Tile 之间的接缝**才会重复搬运输入行。

#### (3) 为什么优先「整行切 H（`Tw = Wo`）」，尽量不切 W？
假设把特征图切成 $N_h \times N_w$ 个空间块，不开启片上复用时，额外重复搬运的 Halo 像素总面积对比：
- **仅切 H（$N_w = 1$，整行条带）**：
  $$\Delta_{\text{H-only}} = (N_h - 1) \cdot \text{ovl}_h \cdot W_i$$
- **同时切 H 和 W（$N_h > 1, N_w > 1$）**：
  $$\Delta_{\text{H+W}} = (N_h - 1) \cdot \text{ovl}_h \cdot W_i + (N_w - 1) \cdot \text{ovl}_w \cdot H_i + \underbrace{(N_h - 1)(N_w - 1) \cdot \text{ovl}_h \cdot \text{ovl}_w}_{\text{四角交叉区被重复搬运 4 次！}}$$

因此，在 NCHW 内存布局下优先保持 **`Tw = Wo`（整行切 H）** 有三大压倒性优势：
1. **W 维零 Overlap + 消除四角二次冗余**；
2. **保持 DRAM NCHW 行内完全连续**，单次 DMA 突发传输（Burst）长度最大化，不打断行连续性；
3. **直接解锁 O3 片上 Halo Line-Buffer Reuse**——因为整行切 H 时，上一块 `hIdx - 1` 末尾的 `overlap_h` 行恰好连续驻留在 SRAM 尾端！

#### (4) O3 杀手锏：片上 Halo Line-Buffer Reuse + Ping-Pong 双缓冲（把 H 切缝重读彻底归零！）
在 Weight-Stationary 且整行切 H（`Tw == Wo` 且 `numH > 1` 且 `overlap_h > 0`）的层（如 `MiniConvNet` 全部大空间卷积、`VGG-11 Conv1`），[NPULowerToCmd.cpp#L441-L470](../lib/Backend/NPULowerToCmd.cpp#L441-L470) 的 O3 调度把 H 维切缝重读彻底消灭：
```text
// 1. 先加载整组权重 W[co0:co0+Tco, 0:Ci, Kh, Kw] 常驻片上 SRAM（跨越全部 H 块零重读！）
DMA_LOAD_3D(W -> wSram)

// 2. Prologue: 预取 hIdx = 0 到 Bank 0 (Ping)
DMA_LOAD_3D(DRAM[hIn0..hIn1] -> Bank 0, pad_t=ph, halo_rows=0, async, ev0)

// 3. Steady-State: 遍历 hIdx = 0 .. numH - 1
for hIdx in 0 .. numH - 1:
    WAIT(currEv)                              // 等 Bank(hIdx&1) 就绪
    if hIdx + 1 < numH:
        // 核心！仅从 DRAM 异步搬运增量新行 [prev_h_raw1, next_h_raw1) ∩ [0, Hi)
        // 同时声明 halo_src_sram = Bank(hIdx&1), halo_rows = overlap_h
        // 硬件直接把 Bank(hIdx&1) 尾部的 overlap_h 行片上拷贝到 Bank((hIdx+1)&1) 顶部 (0 DRAM Bytes!)
        DMA_LOAD_3D(DRAM[newIn0..hIn1] -> Bank((hIdx+1)&1),
                    dst_h_offset = overlap_h,
                    halo_src_sram = Bank(hIdx&1), halo_rows = overlap_h,
                    async, nextEv)
    CONV2D_TILE(Bank(hIdx&1), wSram -> cSram) // 算当前 H 块，与下一块增量行的 DMA 后台并行！
    DMA_STORE_3D(cSram -> DRAM_OUT[h0..h1])
    currEv = nextEv
```
**实测效果**：以 `MiniConvNet` 为例，O2（整行切 H、未开启片上复用）因 `c2_out` 的 `Th=2` 导致相邻切缝重读比例飙升至 **`39.5%`**；O3 一打开 Halo Line-Buffer Reuse，整网 Halo 冗余瞬间归零至 **`0.0%`**！

---

### 2. 4D Conv2D 策略选择与 128 KiB 片上 SRAM 真实内存布局

![4D Conv2D 在 128 KiB 片上 SRAM 中的真实内存布局与策略跃迁](assets/10-conv2d-sram-layout.png)

> 内存布局图：[10-conv2d-sram-layout.png](assets/10-conv2d-sram-layout.png) · 矢量原图：[10-conv2d-sram-layout.svg](assets/10-conv2d-sram-layout.svg)

[NPUTiling.cpp#L112-L240](../lib/Backend/NPUTiling.cpp#L112-L240) 的 `chooseOptimalConv2DTile` 并非死板规则，而是基于 **128 KiB 双缓冲约束 + 精确估算总周期（DMA 字节 + Halo 复用抵扣 + 计算周期 + 启动延迟）** 自动在两种互补数据流间选优：

| 数据流模式 | 触发条件与典型层 | 片上 SRAM 排布 | 为什么最优？ |
| --- | --- | --- | --- |
| **Mode 1 · Weight-Stationary (`WS`) + Halo Reuse** | 浅层/中层 `Ci` 较小、`W_tile` 装得下（`VGG-11 Conv1/2`、`Conv3@INT8`、`MiniConvNet` 浅层） | `C_acc(4B) + Bias(4B) + 2 × Input_bank + 1 × W_full_ci` | 权重一次装完常驻 SRAM，跨越全部 `numH × numW` 空间块零重读；若 `Tw == Wo` 立刻叠加 **O3 片上 Halo 行复用** 实现输入 0% 冗余！ |
| **Mode 2 · Stream-Ci (`Tci < Ci`) 双向双缓冲** | 深层大通道 `Ci = 256/512`，单组权重达 `4.5~9 MiB` 放不下（`VGG-11 Conv4~8`） | `C_acc(4B) + Bias(4B) + 2 × Input_ci_bank + 2 × Weight_ci_bank` | 累加器 `C_acc` 驻留 SRAM 跨全部 `Ci/Tci` 段规约（零部分和写回 DRAM）；同时对输入切片和权重切片做 Ping-Pong 异步预取，把 VGG-11 深层 **MAC 利用率推到 90%+**！ |

> **极佳的面试高光案例（对应上图场景 2 & 场景 3）**：
> - **场景 2（`MiniConvNet c2_out`）**：O3 FP32 下 `W` 常驻占去 `72.0 KB`，被迫把 `Th` 压到 `2`（切 `17` 段 H，SRAM 贴红线 `125.2 KB`）；切到 O4 INT8 后 `W` 暴缩 4× 仅 `18.0 KB`，瞬间把 `Th` 释放到 `7`（仅 `5` 段 H，`Th` 扩大 **3.5×**）！
> - **场景 3（`VGG-11 Conv3`, `128→256, 56×56`）**：O3 FP32 下 `32×128×9×4B = 144 KB > 128 KB` 放不下整组权重，只能走 `Stream-Ci+DB(16段)`；到 O4 INT8 时权重缩 4× 仅 `36 KB`（`Tco=64` 也仅 `72 KB`），代价模型**自动从 `Stream-Ci` 跃迁解锁 `WS+DB(7×7)`**！

---

## 四、双硬件队列周期性能模型与高速仿真器代码走读

- **硬件配置**：[virtual-npu-v1.json](../configs/virtual-npu-v1.json)（`500 MHz`、`128 KiB SRAM`、`16 GB/s = 32 B/cyc`、FP32 `256 MACs/cyc`、INT8 `1024 MACs/cyc`、`dma_setup=32`、`compute_setup=16`）。
- **双引擎时钟与同步模型**（[simulator.py](../python/sim/simulator.py)）：

![双硬件队列异步双缓冲软流水时序图](assets/03-dual-queue-sequence.png)

> 时序图文件：[03-dual-queue-sequence.png](assets/03-dual-queue-sequence.png) · 矢量原图：[03-dual-queue-sequence.svg](assets/03-dual-queue-sequence.svg)

- **4D 视觉仿真核心工程亮点（如何让 7.5G MACs 的 VGG-11 在 Python 里仅用 `287 ms` 跑完且 bit-exact？）**：
  1. **Implicit Im2Col + BLAS 矩阵乘**（[simulator.py#L259-L295](../python/sim/simulator.py#L259-L295)）：利用 `np.lib.stride_tricks.sliding_window_view(inp, (kh, kw), axis=(1, 2))` 零拷贝构造滑窗视图，Reshape 后直接调底层 BLAS `matmul` 完成卷积计算，比纯 Python 滑窗快上千倍！
  2. **`float64` BLAS 实现 INT8 卷积的 bit-exact `int32` 累加**：NumPy 原生不支持 `int8 @ int8 -> int32` BLAS 加速（若用 `int32 @ int32` 会回退慢速 C 循环），而 IEEE-754 `float64` 拥有 **53-bit 尾数精确整数表示范围（高达 $\pm 9 \times 10^{15}$）**，远超 32-bit 整数上限（$\pm 2.14 \times 10^9$）！因此 `w.astype(np.float64) @ col.astype(np.float64)` 再转 `int32`，既能吃满 Apple Accelerate/OpenBLAS 多核峰值，又在数学上与硬件 `int32` 累加器 **100% 比特级一致（0 舍入误差）**！
  3. **片上 Halo 零流量统计**（[simulator.py#L141-L165](../python/sim/simulator.py#L141-L165)）：当 `halo_rows > 0` 时直接从 `halo_src_sram` 拷贝末尾行，不计入 DRAM 流量，并精准核算每层及整网的 `Halo% = (实际读入字节 - 逻辑无重叠输入字节) / 逻辑无重叠输入字节`。

---

## 五、四大基准网络拓扑图与实测消融数据拆解

### 1. 四大网络拓扑与 Tiling 映射图

<details open>
<summary><b>点击展开/折叠 4 张高清网络拓扑与分块映射图</b></summary>

#### (1) `DeepResMLP`（2D 计算密集残差 MLP）
![DeepResMLP 网络拓扑与 Tiling 映射图](assets/05-deep-res-mlp.png)
> 原图：[05-deep-res-mlp.png](assets/05-deep-res-mlp.png) · [05-deep-res-mlp.svg](assets/05-deep-res-mlp.svg)

#### (2) `MiniMobileNet`（2D 倒残差瓶颈，`16× SRAM` 溢出）
![MiniMobileNet 网络拓扑与 Tiling 映射图](assets/06-mini-mobilenet.png)
> 原图：[06-mini-mobilenet.png](assets/06-mini-mobilenet.png) · [06-mini-mobilenet.svg](assets/06-mini-mobilenet.svg)

#### (3) `MiniConvNet`（4D 全场景 Overlap=3/2/1/0 + 奇数尾块 + 4D 残差）
![MiniConvNet 网络拓扑与 Overlap/Tiling 映射图](assets/07-mini-convnet.png)
> 原图：[07-mini-convnet.png](assets/07-mini-convnet.png) · [07-mini-convnet.svg](assets/07-mini-convnet.svg)

#### (4) `VGG-11 Features`（TorchVision 官方主干，`98× SRAM` 溢出，外置 35MB 权重）
![VGG-11 Features 网络拓扑与 98x SRAM 溢出/分块图](assets/08-vgg11-features.png)
> 原图：[08-vgg11-features.png](assets/08-vgg11-features.png) · [08-vgg11-features.svg](assets/08-vgg11-features.svg)

</details>

### 2. 四大网络横向总览（ONNX Runtime 1.32.0 CPU vs 仿真器 vs 虚拟 NPU）

| 基准网络 | 峰值激活 / SRAM | ORT CPU (ms) | Sim O4 (ms) | NPU O0 (ms) | NPU O3 (ms) | NPU O4 (ms) | O0→O4 加速 | FP32 Max Err | INT8 精度 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`DeepResMLP`** | `128 KiB` (`1.0×`) | 0.07 | 2.7 | 1.764 | 0.216 | **0.064** | **27.60×** | `2.86e-6` | `cos=0.99958, top1=92%` |
| **`MiniMobileNet`** | `2.0 MiB` (`16×`) | 0.85 | 30.9 | 27.122 | 3.507 | **1.043** | **26.00×** | `3.34e-6` | `cos=0.99921, top1=95%` |
| **`MiniConvNet`** | `289 KiB` (`2.3×`) | 0.19 | 2.8 | 0.787 | 0.364 | **0.108** | **7.27×** | `3.34e-6` | `cos=0.99972 (32.5 dB)` |
| **`VGG-11 Features`** | **`12.25 MiB` (`98×`)** | 16.83 | 287.6 | 98.585 | 63.195 | **16.075** | **6.13×** | `1.86e-5` | `cos=0.99931 (28.5 dB)` |

### 3. 四网完整逐级消融数据表

#### (A) `DeepResMLP`（2D，`Batch=64`）
| 优化级别 | Cycles | NPU (ms) | Speedup | DRAM (KB) | SRAM Peak | Overlap% | MAC Util% | 精度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **O0 Baseline** | 881,952 | 1.764 | 1.00× | 11,075.0 | 3.0 KB | 0.0% | 8.6% | `max_err=3.34e-6` |
| **O1 +Fusion** | 794,336 | 1.589 | 1.11× | 9,891.0 | 3.1 KB | 0.0% | 9.5% | `max_err=3.34e-6` |
| **O2 +Tiling** | 155,672 | 0.311 | 5.67× | 2,292.8 | 96.2 KB | 0.0% | 48.7% | `max_err=2.86e-6` |
| **O3 +Async DB** | 107,896 | 0.216 | 8.17× | 2,292.8 | 112.2 KB | 60.8% | 70.2% | `max_err=2.86e-6` |
| **O4 +INT8** | **31,960** | **0.064** | **27.60×** | **540.8** | 56.2 KB | 47.8% | 59.3% | `cos=0.99958, top1=92%` |

#### (B) `MiniMobileNet`（2D，`M=1024`，峰值 `16× SRAM`）
| 优化级别 | Cycles | NPU (ms) | Speedup | DRAM (KB) | SRAM Peak | Overlap% | MAC Util% | 精度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **O0 Baseline** | 13,560,832 | 27.122 | 1.00× | 170,656.0 | 3.0 KB | 0.0% | 8.0% | `max_err=3.58e-6` |
| **O1 +Fusion** | 11,628,544 | 23.257 | 1.17× | 144,544.0 | 3.1 KB | 0.0% | 9.3% | `max_err=3.58e-6` |
| **O2 +Tiling** | 2,363,392 | 4.727 | 5.74× | 36,712.0 | 64.2 KB | 0.0% | 45.8% | `max_err=3.34e-6` |
| **O3 +Async DB** | 1,753,344 | 3.507 | 7.73× | 36,712.0 | 80.2 KB | 48.4% | 61.7% | `max_err=3.34e-6` |
| **O4 +INT8** | **521,472** | **1.043** | **26.00×** | **8,872.0** | 56.2 KB | 37.5% | 51.8% | `cos=0.99921, top1=95%` |

#### (C) `MiniConvNet`（4D，`1×3×68×68`，覆盖 Overlap=3/2/1/0 + 奇数尾块）
| 优化级别 | Cycles | NPU (ms) | Speedup | DRAM (KB) | **Halo%** | SRAM Peak | Overlap% | MAC Util% | 精度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **O0 Baseline** | 393,506 | 0.787 | 1.00× | 4,955.5 | 15.6% | 80.0 KB | 0.0% | 32.8% | `max_err=2.86e-6` |
| **O1 +Fusion** | 286,916 | 0.574 | 1.37× | 3,831.2 | 15.6% | 80.0 KB | 0.0% | 45.0% | `max_err=2.86e-6` |
| **O2 +4D Tiling** | 200,528 | 0.401 | 1.96× | 2,013.0 | 39.5% | 116.5 KB | 0.0% | 64.4% | `max_err=3.34e-6` |
| **O3 +HaloReuse+DB** | 182,245 | 0.364 | 2.16× | 1,855.2 | **0.0%** | 125.2 KB | 20.7% | **70.9%** | `max_err=3.34e-6` |
| **O4 +INT8** | **54,160** | **0.108** | **7.27×** | **538.7** | **0.0%** | 108.8 KB | 6.1% | 59.6% | `cos=0.99972 (32.5 dB)` |

#### (D) `VGG-11 Features`（4D 官方骨干，`1×3×224×224`，峰值 `98× SRAM`）
| 优化级别 | Cycles | NPU (ms) | Speedup | DRAM (KB) | **Halo%** | SRAM Peak | Overlap% | MAC Util% | 精度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **O0 Baseline** | 49,292,520 | 98.585 | 1.00× | 498,809.4 | 16.9% | 80.0 KB | 0.0% | 59.3% | `max_err=1.91e-5` |
| **O1 +Fusion** | 44,882,408 | 89.765 | 1.10× | 440,793.4 | 16.9% | 80.0 KB | 0.0% | 65.1% | `max_err=1.91e-5` |
| **O2 +4D Tiling** | 37,787,208 | 75.574 | 1.30× | 243,118.2 | 20.0% | 122.5 KB | 0.0% | 77.4% | `max_err=1.86e-5` |
| **O3 +HaloReuse+DB** | 31,597,688 | 63.195 | 1.56× | 241,947.5 | 18.8% | 124.1 KB | **74.3%** | **92.5%** | `max_err=1.86e-5` |
| **O4 +INT8** | **8,037,631** | **16.075** | **6.13×** | **45,151.7** | 17.5% | 122.5 KB | 66.4% | 90.9% | `cos=0.99931 (28.5 dB)` |

---

### 4. 面试官最爱追问的 6 个反直觉数据细节（2D × 3 + 4D × 3）

#### 细节 A（2D）：为什么 `MiniMobileNet` 峰值激活大 16×，但 O3 峰值 SRAM（`80.2 KB`）反比 `DeepResMLP`（`112.2 KB`）低？
- 片上 SRAM 取决于单个活跃算子的 Tile 组合：`DeepResMLP` 的 `K=256 (numK=4)` 在 FP32 下恰好触发 `Pin-A + DB`（`16+0.25+4×16+2×16 = 112.25 KB`）；而 `MiniMobileNet` 的 `K=512 (numK=8)` 在 FP32 下 `Pin-A` 需 `176.25 KB > 128 KB`，自动回退流式双缓冲（`80.25 KB`），到 O4 INT8 才以 `56.25 KB` 解锁 `Pin-A`！

#### 细节 B（2D）：为什么切到 O4（INT8）后，Overlap% 和 MAC Util% 反而略降？
- FP32 下单块 `64³` 计算 `1040 cyc` vs DMA `1088 cyc` 几乎 1:1 匹配；INT8 下计算骤降 4× 到 `272 cyc`，导致：① 固定 `dma_setup=32 / compute_setup=16` 占比翻 4 倍；② 同步 `quantize / dequantize / VecOp / DMA_STORE` 占比上升；③ `Pin-A` 解锁消除了可重叠的异步 `A` 加载（分母变小但总耗时暴降 **3.3×+**）。

#### 细节 C（2D）：为什么 `MiniMobileNet` O3 掩盖率（`48.4%`）低于 `DeepResMLP`（`60.8%`）？
- `b1_exp` / `b2_exp` 的 `K=64 (numK=1)` 无法触发 K 维内双缓冲，且含 2 处超大同步残差 `VecOp`。

#### 细节 D（4D 超高频！）：为什么 `MiniConvNet` 开启 O2（4D Tiling）后，Halo% 反而从 `15.6%` 飙升到了 **`39.5%`**，然后 O3 又瞬间归零到 **`0.0%`**？
- **精准解释**：看 `c2_out`（`32→64, 34×34, 3×3/s1`）！O0 朴素分块用 `16×16` 双向切 H+W，每个块内重复加载权重但单块空间较大；而 O2 的代价模型为了实现 **`Weight-Stationary`（72 KB 权重常驻不重读！）并让 W 维零切缝（`Tw=34`）**，在 FP32 下只剩 `~53 KB` 给激活，于是选出 `Th=2, Tw=34`（切 17 条薄行带，每条 `2` 行带 `2` 行切缝重叠 → 若不复用片上 Halo，输入重读看似高达 `39.5%`，但权重零重读已经让总 DRAM 从 `3,831 KB` 暴降到 `2,013 KB`！）。紧接着 O3 一打开 **片上 Halo Line-Buffer Reuse**，16 条内部切缝全部片上拷贝 `0 DRAM Bytes`，**既保住了 Weight-Stationary 零权重重读，又把输入 Halo 彻底打成 `0.0%`**！这正是 Pass 3 与 Pass 4 协同优化的绝佳例证！

#### 细节 E（4D）：为什么 `VGG-11 Features` O0→O4 加速比是 **`6.13×`**，不像 `DeepResMLP` / `MiniMobileNet` 那样达到 `26×~27×`？
- **精准算账**：因为 **VGG-11 的 O0 Baseline 起点就已经高度 Compute-Bound（MAC 利用率高达 `59.3%`）**！`3×3` 卷积在每个 `16×16` 空间块内有 9 倍感受野权重复用（`Conv5~8` 更是 `256~512` 通道大计算量），不像 2D `16³` 矩阵乘（O0 MAC 利用率仅 `8.0%`）那样惨重受困于访存瓶颈。FP32 下把 MAC 利用率从 `59.3%` 拉到接近理论极限的 **`92.5%`**（接近 `1.56×` 上限），再叠加 INT8 4× 算力翻倍，理论极限就在 `1.56 × 4 ≈ 6.2×`，实测 **`6.13×`** 几乎榨干了硬件天花板！

#### 细节 F（4D）：为什么 `VGG-11 Features` 在 O3/O4 下仍有 **`17.5%~18.8%`** 的 Halo%，没有像 `MiniConvNet` 那样降到 `0.0%`？
- 看逐层策略一目了然：`VGG-11 Conv1` 确实通过 `WS+HaloReuse(224H)` 实现了 **0% Halo**，但 **`Conv2`（`112×112`, `64→128`）** 权重 `288 KB > 128 KB` 无法整组常驻，代价模型选了 `(8, 7, 32, 64)` 切了 W 维（同时切 `Tco=32` 导致同一输入跨 4 组 `Co` 重读）；而 **`Conv4~6`（`56×56 / 28×28`, `256~512` 通道）** 走 `Stream-Ci`，每换一段 `Ci` 片上只缓存当前 `Ci` 切片、无法跨全部 `Ci` 常驻 2 行全通道 Halo（`512 × 2 × 56 × 4B = 224 KB > 128 KB` 物理上装不下！），因此保留了约 `17.5%` 的切缝重读；而 **`Conv7/8`（`14×14`）** 空间整块装入（`Th=14, Tw=14`），空间 Halo 再次归零！

---

## 六、高频面试深挖问答（22 题）

### 模块 A：IR 分层与 MLIR 架构

#### Q1. 为什么不直接用 MLIR 内置的 `linalg` / `tosa` Dialect，而是自定义 `top` 和 `npu` 两层 Dialect？
- 参考 **TPU-MLIR** 的工业界端侧 NPU 分层范式：`top` 对应硬件无关算子图（与 ONNX 语义 1:1 对应），`npu` 承载硬件计算层（量化/Tiling）与粗粒度指令层（`dma_load_3d` / `conv2d_tile` / `matmul_tile` / `wait`），能精准表达片上 SRAM 静态布局、硬件补零、片上 Halo 行复用与异步事件同步。

#### Q2. Command IR 为什么用独立 MLIR Op，而不是塞进一个大 `DictionaryAttr`？
- 在 `MiniMobileNet` / `VGG-11` 上指令数达数千至数万条，独立 `NPU_CmdOp`（带 `MemoryEffects<[MemRead, MemWrite]>` 防 DCE 误删）天然支持 MLIR 打印、Verifier 校验，未来可直接写指令重排、Barrier 合并、Dead DMA 消除等后端 Pass。

#### Q3. 为什么 `NPULowerToCmd` 结束时要把函数签名擦除为 `func.func @main()`？
- Command IR 已完成类似 Bufferization + 静态地址规划，所有张量都绑定物理 DRAM 基址（`npu.dram_tensors`），擦除旧 `tensor<...>` 签名避免 SSA 类型悬空。

---

### 模块 B：Pass 1 图级算子融合（`TopFusion`）

#### Q4. `GreedyPatternRewriteDriver` 如何避免先匹配短模式（`MatMul+Bias`）而漏掉 `ReLU`？
- 通过 `PatternBenefit`（`4 > 3 > 2 > 1`）优先匹配长模式，同时补全接力规则 `FuseFusedMatMulRelu`，保证无论工作队列遍历顺序如何，最终都满足**汇流性（Confluence）**收敛到完全融合态。

#### Q5. 为什么融合必须检查 `hasOneUse()`？什么情况下可以放宽？
- 防止擦除被多处引用的中间节点导致 SSA 悬空或重复执行昂贵的 MatMul/Conv；仅当被复制节点是极廉价的逐元素算子（如 `Cast` / `ReLU`）且重算代价远小于 DRAM 往返时才允许放宽。

#### Q6. `TopFusion` 把 `onnx.name` 从 `relu` 继承到融合节点有什么深意？
- 校准表 `calibration.json` 是按原始 ONNX 张量名记录的动态范围；融合节点对外输出等价于 `relu` 输出（非负截断），若误继承 `matmul/conv` 名字会导致 INT8 `out_scale` 错位、精度崩坏。

---

### 模块 C：Pass 2 对称 INT8 PTQ 量化（`NPUQuantize`）

#### Q7. 为什么选对称量化（`zero_point = 0`）而不是非对称量化？
- 硬件极简：① 矩阵乘/卷积展开的 3 个 zero-point 交叉补偿项全归零；② `ReLU`、`MaxPool` 保序且 Scale 透传；③ **Conv2D 硬件零填充（Zero Padding）时 `0.0f` 精确对应整数 `0`**，省去非对称量化下 padding 需填 `zero_point` 的硬件复杂度。缺点是对 ReLU 后非负激活浪费负数半轴（可演进为 `UINT8`）。

#### Q8. INT8 累加器为什么必须用 `INT32`（4 字节），而不是 `INT16`？
- `(-127) × (-127) = 16,129`，规约长度只要 `>= 3` 就会爆 `INT16`（32,767）；`INT32` 上限 $2.14 \times 10^9$，即使 VGG-11 深层 `512 × 3 × 3 = 4,608` 规约也绝不溢出。因此 2D/4D 的 `C_acc` 在 INT8 下仍按 4 字节规划 SRAM。

#### Q9. 残差 `Add` 双分支不同 Scale 怎么量化对齐？
- `npu.add` 同时携带 `lhs_scale / rhs_scale / out_scale`，向量单元先按各自 Scale 反量化到高精度浮点域相加+ReLU 再按 `out_scale` 重定量化（纯定点芯片上对应 `gemmlowp` 定点乘+右移）。

#### Q10. 当前 MinMax 校准遇到离群值（Outlier）怎么办？
- 工业演进路径：① 权重升级 **Per-Channel（逐输出通道）量化**；② 激活校准升级 **KL 散度 / Percentile (99.9%) / MSE**；③ 首尾敏感层混合精度（FP16/INT16）；④ LLM 场景引入 SmoothQuant / AWQ。

---

### 模块 D：Pass 3 & Pass 4 — 2D MatMul Tiling、SRAM 规划与双缓冲

#### Q11. 2D Tiling 代价函数为什么以算术强度（AI）为第一优先级？
- `virtual-npu-v1` 的 FP32 Roofline 拐点为 `8 MACs/Byte`（INT8 `32 MACs/Byte`）。`16³`（AI=2）卡死在 Memory-Bound，`64³`（AI=8）踩上拐点且单块计算量放大 64× 摊薄固定启动开销。

#### Q12. 2D 为什么选 Output-Stationary (`K` 最内层) + Input-Stationary (`Pin-A`)？局限是什么？
- `C` 是 4 字节累加器且末尾绑定 Epilogue，驻留 SRAM 零部分和写回；外层叠加 `Pin-A` 对宽输出层收益极大。但在 `M >> N` 且 `numN == 1` 的瘦长输出层（如 `MiniMobileNet Project`）`Pin-A` 无法触发，后续可在 2D 代价模型里像 4D Conv2D 一样加入 `Weight-Stationary B` 自动二选一。

#### Q13. `MiniMobileNet` 的 `2.0 MiB (16× SRAM)` 大层是怎么安全塞进 `128 KiB` SRAM 的？
- 切为 256 个 `64³` 子块；O3 FP32 下 `Pin-A` 需 `176.25 KB > 128 KB`，自动回退流式双缓冲（`80.25 KB`）；O4 INT8 下切片缩 4×，自动以 `56.25 KB` 重新解锁 `Pin-A + DB`。

#### Q14. 双缓冲异步 DMA 如何防止 RAW 和 WAR 数据竞争？
- **RAW（写后读）**：编译器在计算前显式插入 `npu.wait(event_id)`；**WAR（读后覆写）**：仿真器通过 `sram_read_done[addr]` 建模硬件读完成门控（无硬件互锁芯片上则反向插入 `compute_done` 事件）。

#### Q15. DRAM 和 SRAM 内存规划有没有做跨算子复用？
- **SRAM**：算子间顺序执行，每个 Op 从偏移 `0` 分配，天然 100% 复用；**DRAM**：目前 Bump-Pointer 线性分配便于逐层对齐，后续可做基于 Liveness Interval 的 **Greedy-by-Size-Ordered（TFLite Arena）** 压低 50%+ 峰值 DRAM，更高阶则是 **Layer Group 跨层片上融合**。

---

### 模块 E：性能模型与演进路线

#### Q16. 双队列性能模型与真实 NPU 硅片相比有哪些简化？
- 属于指令级分析模型（Cycle-Approximate），尚未建模：① DRAM Bank Conflict / Row-Buffer 命中率 / 非连续 Strided 突发衰减；② SRAM Multi-Bank Conflict 与 NoC 拥塞；③ 脉动阵列 Fill/Drain 及非对齐尾块空转。定位是 Pass 消融与优化方向验证的代理模型。

#### Q17. 为什么 Python 仿真器跑 7.5G MACs 的 `VGG-11` O4 只要 `287 ms`，而 O0 要 `915 ms`？
- ① 底层使用零拷贝 `as_strided` / `sliding_window_view` + **`float64` BLAS** 执行每个 Tile，真正瓶颈是 Python 解释器的指令分发循环次数；② O0 有 `16,688` 个卷积 Tile，O2 缩减为 `7,904` 个（`2.1×`），直接把仿真时间压缩 3 倍多！

#### Q18. 既然 4D Conv2D / MaxPool / VGG-11 Features 已经落地，下一步排优先级最高的 3 个演进方向是什么？
1. **P0 — 多层片上融合（TPU-MLIR Layer Group）+ DRAM 静态 Liveness 复用**：把相邻 `Conv → Conv → Pool` 或 `Expand → Project` 留在 SRAM 按行带流水执行，从尾层逐层反推多层 Halo，直接消灭 `VGG-11` 12.25 MiB 浅层特征图的 DRAM 写回；
2. **P1 — Per-Channel INT8 量化 + 2D Weight-Stationary + 双 C 异步 `DMA_STORE`**：进一步把 INT8 精度推近无损、消除同步写回与 `numN==1` 权重重读瓶颈；
3. **P2 — 符号动态 Shape（Symbolic Shape）+ W4A16 + FlashAttention 算子**：支撑端侧 LLM Decode 变长序列与 KV Cache。

---

### 模块 F：4D Conv2D Tiling、Overlap 推导、片上 Halo 复用与外置大权重（新增核心必考 4 题！）

#### Q19. 【白板手推题】Conv2D 切 H / 切 W 时，输入坐标、硬件零填充、以及相邻切缝的 Overlap 怎么精确计算？如果带 `dilation` 呢？
- **考察点**：能否不看笔记当场写出边界不越界、零填充不重读的精确公式。
- **回答要点**：
  - 对输出半开区间 `[h0, h1)`：
    1. 逻辑输入区间：`h_raw0 = h0 * sh - ph`，`h_raw1 = (h1 - 1) * sh + Kh_eff - ph`（其中 $K_h^{\text{eff}} = (K_h - 1) \cdot d_h + 1$）；
    2. DRAM 合法裁剪：`h_in0 = max(0, h_raw0)`，`h_in1 = min(Hi, h_raw1)`；
    3. 片上硬件补零：`pad_t = max(0, -h_raw0)`，`pad_b = max(0, h_raw1 - Hi)`（仅边界块非零，0 DRAM 流量）；
    4. 相邻切缝 Overlap：`overlap_h = max(0, prev_h_raw1 - next_h_raw0) = max(0, Kh_eff - sh)`；W 维完全对称。
  - **追问延伸**：同时切 H 和 W 时，额外搬运量不仅包含横纵两条切缝，还会多出一个二次项 **`(Nh - 1)(Nw - 1) · ovl_h · ovl_w`**（四角像素被重复读 4 次！），因此 NCHW 下应优先整行切 H（`Tw = Wo`）。

#### Q20. 你们在 O3 实现的「片上 Halo Line-Buffer Reuse」具体是怎么和 Ping-Pong 双缓冲配合的？有没有可能产生数据竞争？如果推广到多层融合（Layer Group）怎么算 Overlap？
- **考察点**：硬件缓冲复用与并发调度细节 + 工业级 TPU-MLIR 拓展视野。
- **回答要点**：
  - 当 `Tw == Wo`、`numH > 1`、`overlap_h > 0` 且处于 Weight-Stationary 时：Tile `hIdx` 正在 `Bank(hIdx & 1)` 上被 `CONV2D_TILE` 读取计算的同时，我们异步发射下一块 `hIdx + 1` 的 `DMA_LOAD_3D` 到空闲的 `Bank((hIdx + 1) & 1)`：
    - 顶部 `overlap_h` 行：直接从 `Bank(hIdx & 1)` 末尾只读拷贝到新 Bank 顶部（**`Bank(hIdx & 1)` 在计算期间是只读的，所以并发读取其尾行完全无数据竞争！**），耗时极短且 **0 DRAM Bytes**；
    - 下方新增行：仅从 DRAM 异步搬运 `[prev_h_raw1, h_raw1) ∩ [0, Hi)`，写入新 Bank 的 `dst_h_offset = overlap_h` 处。
  - **推广到多层 Layer Group**：从末层输出 Tile `[h0, h1)` 出发，沿着 Group 内的算子链**逐层反向套用公式 1** 推算每层所需切片窗口（例如两层 `3×3/s1` 连续卷积的等效感受野为 `5×5`，第一层输入的 Overlap 累加为 `4` 行），再用 DP 权衡“多层边界重算开销” vs “省下的中间特征图 DRAM 流量”。

#### Q21. 为什么 `VGG-11` 必须引入外置权重机制（`top.weight` / `npu.weight`）？为什么你们只做 `VGG-11 Features` 而不是把后面的 3 层 Linear（分类头）也接上？
- **考察点**：大模型编译器工程意识与抓主要矛盾的架构权衡能力。
- **回答要点**：
  1. **外置权重**：VGG-11 Features 权重 `35 MB` 若按十六进制内联进 MLIR 文本会膨胀为 `70 MB`，每个 Pass 读写解析极慢；抽象为 `top.weight / npu.weight {offset, nbytes}` 引用外部 `raw_weights.bin`（量化后流式生成 `8.8 MB weights_i8.bin`）后，整个 VGG-11 的 MLIR 文件始终只有 **`6.5 KB`**，编译耗时 `< 100 ms`！
  2. **聚焦 Features 的理性取舍**：官方 VGG-11 全网 1.33 亿参数里，前 8 层卷积 + 5 次 MaxPool 只占 `35 MB` 权重却贡献了 **超过 98% 的计算量（`7.5G MACs`）和全部空间 Tiling / Overlap 难点**；而后 3 层 Linear 仅首层权重就高达 **`392 MiB`**（占全网权重 93%），本质只是已经验证过的 2D MatMul（外加一个 `NHWC↔NCHW Flatten` 布局顺序注意点）。先以 `VGG-11 Features` 攻克 4D 视觉核心难点、用最小磁盘与回归开销把 CTest 跑进 14 秒，是典型的 MVP 工程决策。

#### Q22. 你的仿真器怎么用 `float64` BLAS 做 INT8 卷积，能保证和硬件 `INT32` 累加器完全一致吗？会不会有浮点精度误差？
- **考察点**：IEEE-754 浮点数底层原理与高性能数值计算功底。
- **回答要点**：
  - IEEE-754 双精度 `float64` 拥有 **52 位显式尾数 + 1 位隐含前导 1 = 53 bit 精确整数表示能力**，可以**无损精确表示 $[-2^{53}, 2^{53}]$（约 $\pm 9 \times 10^{15}$）范围内的每一个整数**！
  - 而 `INT8 × INT8 → INT32` 累加器最大绝对值不超过 $2^{31}-1 \approx 2.14 \times 10^9 \ll 2^{53}$，因此所有中间乘积和累加和都严格落在 `float64` 的精确整数区，**不存在任何 1-ULP 舍入误差**，转回 `int32` 与逐元素 `int32` 硬件累加器 **100% bit-exact**，同时借力底层 BLAS 把 7.5G-MAC VGG-11 的全精度仿真压到 **`287 ms`**！

---

## 七、考前 15 分钟速览清单

1. **图集速览（10 张图，按序扫一遍建立脑内画面）**：
   - 主线图：[01-compiler-pipeline](assets/01-compiler-pipeline.png) · [02-sram-layout](assets/02-sram-layout.png) · [03-dual-queue-sequence](assets/03-dual-queue-sequence.png) · [04-crosscutting-themes](assets/04-crosscutting-themes.png)
   - 四网拓扑：[05-deep-res-mlp](assets/05-deep-res-mlp.png) · [06-mini-mobilenet](assets/06-mini-mobilenet.png) · [07-mini-convnet](assets/07-mini-convnet.png) · [08-vgg11-features](assets/08-vgg11-features.png)
   - Conv2D 核心：[09-conv2d-overlap-math](assets/09-conv2d-overlap-math.png) · [10-conv2d-sram-layout](assets/10-conv2d-sram-layout.png)
2. **源码关键定位**：
   - [TopFusion.cpp](../lib/Transforms/TopFusion.cpp)（6 条融合、`benefit`、`hasOneUse`、`preserveOnnxName`）
   - [NPUQuantize.cpp](../lib/Backend/NPUQuantize.cpp)（对称量化、外置权重流式量化 `35M→8.8M`、`MaxPool/ReLU` Scale 透传）
   - [NPUTiling.cpp](../lib/Backend/NPUTiling.cpp)（2D AI 搜索 + 4D Conv2D Cycle/Halo 代价模型、`Tw=Wo` 优先、`WS` vs `Stream-Ci`）
   - [NPULowerToCmd.cpp](../lib/Backend/NPULowerToCmd.cpp)（2D `Pin-A` + 双缓冲；4D 反推裁剪公式 + 硬件补零 + O3 Halo 行复用）
   - [simulator.py](../python/sim/simulator.py)（双队列时钟 + `sram_read_done` WAR + `sliding_window_view` + `float64` BLAS 精确 INT8 + `Halo%`）
