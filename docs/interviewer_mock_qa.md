# MiniNPUCompiler 资深 MLIR / AI 编译器面试官模拟拷打与应答手册

> **设定说明**：本文档完全站在**一线 AI 芯片 / AI Infra 资深面试官**（如华为昇腾 CANN、地平线 BPU、寒武纪 NeuWare、算能 TPU-MLIR、字节/阿里/NVIDIA 编译器团队）的视角出题。
> - **信息边界**：面试官**看不到你的源码实现**，只看过你简历上的项目简述、架构流水线框图以及 `O0 → O4` 性能消融指标；因此所有主问题均从**简历陈述、架构图和反直觉指标**切入，追问则顺着你的回答层层深挖。
> - **重心分布**：共 **24 题**，其中 **22 题（92%）** 聚焦架构图红框内的核心编译器中后端（**三层 IR 架构与 Dialect Conversion、Pass 1 图级融合、Pass 2 INT8 量化、Pass 3 2D/4D SRAM 感知 Tiling、Pass 4 内存分配与双缓冲异步 DMA 降级、以及 4D Conv2D Overlap/Halo 行复用与外置大权重**），**2 题（8%）** 覆盖外围闭环仿真验证与架构演进视野。

---

## 面试官视角：手头的「简历摘要」与考察维度

在开始提问前，面试官面前的简历与性能数据大致如下：

- **项目简介**：基于 C++17 + LLVM/MLIR + Python，参考 TPU-MLIR 分层思想实现支持 **2D MatMul + 4D Vision（`Conv2D` / `MaxPool2D` / 4D 残差 / 外置大权重）** 的端侧 NPU 编译器与周期级双队列仿真器，打通 `ONNX → Top Dialect → NPU Compute IR → NPU Command IR → 周期仿真 → ONNX Runtime 1.32.0 精度与耗时对齐` 闭环，包含 4 个核心优化 Pass（`--top-fuse`、`--npu-quantize`、`--npu-tiling`、`--npu-lower-to-cmd`）。
- **目标虚拟 NPU 配置**：`500 MHz`、`128 KiB SRAM (64B 对齐)`、`16 GB/s DRAM (32 B/cyc, setup 32)`、`FP32 256 / INT8 1024 MACs/cyc`。
- **简历展示的四大基准实测消融指标（含 ONNX Runtime 1.32.0 CPU 对照）**：

| 基准网络 | 关键特征 | ORT CPU | O0 Baseline | O1 +融合 | O2 +Tiling | O3 +双缓冲/Halo | O4 +INT8 量化 | 端到端收益 |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| **DeepResMLP** | 2D 5 层残差，Batch=64 | `0.07 ms` | `881,952 cyc`<br>MAC 8.6% | `794,336 cyc`<br>`1.11×` | `155,672 cyc`<br>`5.67×` | `107,896 cyc`<br>Ovl **60.8%** / MAC **70.2%** | `31,960 cyc` (`0.064 ms`)<br>Ovl 47.8% / MAC 59.3% | **27.60× 加速**<br>DRAM 降 **20.5×**<br>`cos=0.99958, top1=92%` |
| **MiniMobileNet** | 2D 倒残差，激活 `2.0 MiB` (`16×`) | `0.85 ms` | `13.56M cyc`<br>MAC 8.0% | `11.63M cyc`<br>`1.17×` | `2.36M cyc`<br>`5.74×` | `1.75M cyc`<br>Ovl **48.4%** / MAC **61.7%** | `521,472 cyc` (`1.043 ms`)<br>Ovl 37.5% / MAC 51.8% | **26.00× 加速**<br>DRAM 降 **19.2×**<br>`cos=0.99921, top1=95%` |
| **MiniConvNet** | 4D 全场景 Overlap=3/2/1/0 + 奇数尾块 | `0.19 ms` | `393,506 cyc`<br>Halo 15.6% | `286,916 cyc`<br>`1.37×` | `200,528 cyc`<br>**Halo 39.5%** | `182,245 cyc`<br>**Halo 0.0%** / MAC **70.9%** | `54,160 cyc` (`0.108 ms`)<br>**Halo 0.0%** / DRAM 降 9.2× | **7.27× 加速**<br>FP32 `3.34e-6`<br>`cos=0.99972 (32.5 dB)` |
| **VGG-11 Features** | 官方主干，`7.5G MACs`，`98× SRAM`，`35M` 外置权重 | `16.83 ms` | `49.29M cyc`<br>MAC 59.3% | `44.88M cyc`<br>`1.10×` | `37.79M cyc`<br>DRAM 腰斩 | `31.60M cyc`<br>Ovl **74.3%** / MAC **92.5%** | `8.04M cyc` (`16.075 ms`)<br>DRAM 降 **11.0×** | **6.13× 加速**<br>MLIR 仅 **`6.5 KB`**<br>`cos=0.99931 (28.5 dB)` |

> **资深面试官的惯用打法**：绝不泛泛而谈概念，而是紧盯 **(1) MLIR 工程机制是否真写过代码、(2) Pass 之间的耦合与边界条件、(3) 硬件约束与 Roofline 算账能力、(4) 性能表格中反直觉数据的归因**。

---

## 模块一：三层 IR 架构设计与 Dialect Conversion（3 题 · 15%）

### Q1. 为什么一定要设计三层 IR（Top → NPU Compute → NPU Command），而不是直接复用 MLIR 官方的 `TOSA` / `Linalg` / `MemRef` 路线？

- **考察意图**：考察对 MLIR “渐进式下沉（Progressive Lowering）” 哲学的真实理解，以及是否能区分 **通用 CPU/GPU 循环编译路线** 与 **端侧 NPU 粗粒度指令集路线** 的差异。
- **参考回答**：
  > 我将 IR 拆为三层，本质是按「关注点分离」逐步引入硬件约束：**Layer 1（Top Dialect）**完全硬件无关，保留纯数学语义，专门处理图级算子融合和形状/广播校验；**Layer 2（NPU Compute IR）**仍然保持 Tensor SSA 语义，但开始感知硬件位宽、量化 Scale 和 SRAM 容量，负责 INT8 量化与 Tiling 决策；**Layer 3（NPU Command IR）**彻底剥离 Tensor SSA，显式展开为带物理 DRAM/SRAM 偏移和异步事件 ID 的指令流。
  > 之所以没有直接走 `Linalg → Affine/SCF → MemRef → LLVM`，是因为端侧 NPU 通常是**粗粒度矩阵/DMA 协处理器架构（CISC-like）**，硬件执行单元直接吞吐 `64×64` Tile 和 2D Strided DMA，而不是标量循环指令。参考 TPU-MLIR 自定义 `top`/`npu` 方言，能更干净地表达 Epilogue 融合、Pin-A 驻留和双缓冲异步事件，避免在通用循环 IR 里做大量无意义的拆解再重新匹配（Pattern Recovery）。
- **面试官追问**：
  1. **追问 1**：如果在工业级项目里要支持上百个 PyTorch/ONNX 算子，每层都手写自定义 Op 维护成本极高，你怎么权衡复用 `TOSA`/`StableHLO` 和自研 Dialect？
     - *破局思路*：前端接入复用 `StableHLO`/`TOSA`（承担标准化算子集、常量折叠与基础图变换），进入后端后再 Lower 到自研 NPU Dialect 承接量化、Tiling、Layer Group 和硬件指令映射，兼顾生态复用与硬件表达力。
  2. **追问 2**：你的 NPU Compute IR 和 NPU Command IR 同属 `npu` 这一个 Dialect 还是拆成了两个 Dialect？如果混在同一个 Dialect 里，怎么保证 Pass 之间不会出现高层 Op 和底层指令 Op 混杂的非法状态？
     - *破局思路*：目前放在同一 `npu` Dialect 中分两组 Op（Compute Op 带 `Pure` Trait、Cmd Op 带 `MemoryEffects<[MemRead, MemWrite]>`），通过 Pass 流水线边界和 Verifier 保障；在大型工程里拆成独立 `npu_compute` / `npu_cmd` Dialect 配合 `ConversionTarget` 做 `FullConversion` 会更严谨，能在编译期强制禁止混杂。

---

### Q2. 你在 Top 到 NPU Compute 之间做了一次 Dialect Conversion（`--top-to-npu`），能讲讲 MLIR Dialect Conversion 框架是怎么工作的吗？你选了哪种 Conversion 模式？

- **考察意图**：验证是否真正在 C++ 里写过 MLIR Conversion Pass（`ConversionTarget` / `OpConversionPattern` / `applyFullConversion` vs `applyPartialConversion`），这是 NPU 编译器面试的必考真题。
- **参考回答**：
  > `--top-to-npu` 是基于 MLIR 标准 Dialect Conversion 框架实现的，核心包含 `ConversionTarget` 和一组 `OpConversionPattern`。我把 `top` Dialect 整体标记为 **Illegal**，把 `npu`、`arith`（承接权重常量）和 `func`（承接函数骨架）以及 `ModuleOp` 标记为 **Legal**，然后调用 **`applyFullConversion`**。
  > 之所以用 Full Conversion 而不是 Partial Conversion，是因为这一步必须作为严格的编译期闸门——如果图里残留了任何一个未被覆盖的 `top` 算子，框架会立刻报错拦截，避免把非法算子漏到下游量化和 Tiling 阶段。同时在这一层，我还顺带做了**算子收敛（Canonicalization）**：把融合前的 `top.matmul` 和融合后的 `top.fused_matmul` 统一降级为同一个 `npu.matmul`（带可选 bias 和 `has_relu` 属性），把 `top.add` 和 `top.fused_add_relu` 统一收敛为 `npu.add`，大幅降低了后续量化、Tiling、Lowering 三个 Pass 的分支复杂度。
- **面试官追问**：
  1. **追问 1**：`OpConversionPattern` 里的 `OpAdaptor`（`adaptor.getLhs()`）和直接调 `op.getLhs()` 有什么本质区别？
     - *破局思路*：当配合 `TypeConverter` 做类型转换时，`op.getLhs()` 拿到的还是转换前的旧类型 Value，而 `adaptor.getLhs()` 拿到的是经过 `TypeConverter` 映射后的新类型 Value；即便当前 Top→NPU 都是 FP32，养成用 `adaptor` 的习惯也是 MLIR 最佳实践。
  2. **追问 2**：如果遇到 `failed to legalize operation 'top.xxx'` 这类 Dialect Conversion 报错，你平时怎么快速定位根因？
     - *破局思路*：使用 `-debug-only=dialect-conversion` 查看每个 Op 的 Legalization 轨迹和 Pattern 失败原因，配合 `--mlir-print-ir-after-all` 检查前置 Pass 输出的 IR 类型/属性是否满足 Pattern 约束。

---

### Q3. 你的 Layer 3（NPU Command IR）把每条硬件动作（`dma_load`、`matmul_tile`、`wait`）都设计成了独立的 MLIR Operation，并且没有返回值（不再是 Tensor SSA），这样做在 MLIR 里会遇到什么坑？你是怎么处理的？

- **考察意图**：考察对 MLIR **SideEffect / MemoryEffects Trait、DCE（死代码消除）、Verifier 以及函数签名语义** 的实战踩坑经验。
- **参考回答**：
  > 无返回值的 MLIR Operation 有两个非常经典的工程坑。第一个是**会被 MLIR 优化器（如 Canonicalizer 或 DCE）当成死代码直接删掉**！因为如果误给它加上 `Pure` 或 `NoMemoryEffect` Trait，MLIR 会认为“无返回值且无副作用 = 无用指令”。所以在 TableGen 定义 `NPU_CmdOp` 时，我显式标注了 `MemoryEffects<[MemRead, MemWrite]>`，告诉框架这些指令会读写物理片上/片外内存，绝不能随意消除或乱序重排。
  > 第二个坑是**函数签名的 SSA 悬空问题**：Command IR 的指令已经全部通过物理 `dram_offset` 和 `sram_addr` 交互，所有高层 Compute Op 都被删掉了，如果 `func.func` 还保留原来的 `(%arg0: tensor<...>) -> tensor<...>` 签名和 `func.return %res`，IR Verifier 会直接报错。因此 Lowering 最后会把所有张量的物理布局汇总挂载到函数元数据 `npu.dram_tensors`，并把函数签名清空为 `func.func @main()`，由下游 Codegen 和 Runtime 按元数据绑定宿主输入输出内存。
- **面试官追问**：
  1. **追问 1**：你既然说“无返回值且标注了 `MemRead/MemWrite`”，那为什么不直接在 MLIR 里用 `memref` 类型来做 Bufferization，反而自己手写了一套整数 `dram_offset`/`sram_addr` 属性？
     - *破局思路*：对于单核显式 Scratchpad 的静态 NPU 模型，固定物理偏移属性非常轻量化且与 `program.json` 零阻抗映射；但缺点是丢掉了 MLIR 别名分析（Alias Analysis）和通用 `memref` Pass 生态。若后续需要做复杂的跨算子内存规划或指令重排，引入带 `AddressSpace`（如 `memref<..., 1>` 表示 SRAM）的 MemRef 抽象会更有优势。
  2. **追问 2**：你的 Command IR 里的 `npu.zero` / `npu.dma_load` 等 Op 都是用 TableGen ODS 生成的吗？你在 Top/NPU Op 里写了哪些 Verifier 校验？
     - *破局思路*：全部用 TableGen ODS 定义，配合 `StaticShapeTensorOf<[F32, I8]>` 静态约束和自定义 `verify()` 检查 MatMul 的 `[M, K] × [K, N] → [M, N]` 维度匹配、元素类型一致、1D Bias 长度等于 `N`，以及 Add 的同形状或 1D 广播合法性，把前端导入或 Pass 改写引入的错误尽早暴露在 IR 校验阶段。

---

## 模块二：Layer 1 & Pass 1 — `--top-fuse` 图级算子融合（3 题 · 15%）

### Q4. 我看你在 Top Dialect 层做了 `MatMul+Bias+ReLU` 和 `Residual Add+ReLU` 的图级融合，你在 MLIR 里是怎么实现这些模式匹配的？如果同时存在多个重叠模式（比如 `MatMul+Bias` 和 `MatMul+Bias+ReLU`），你怎么保证匹配不会提前截断或陷入死循环？

- **考察意图**：考察 MLIR `GreedyPatternRewriteDriver` 的内部调度机制、`PatternBenefit` 的局限性，以及重写系统的**汇流性（Confluence）**和**终止性（Termination）**。
- **参考回答**：
  > 图级融合是通过 MLIR 的 `GreedyPatternRewriteDriver` 配合一组 `OpRewritePattern` 实现的。面对长短模式重叠的问题，我做了两层保障：第一层是给长模式设置更高的 **`PatternBenefit`**，例如 `MatMul+Bias+ReLU` 权重为 4，`MatMul+Bias` 为 3，`MatMul+ReLU` 为 2，`Add+ReLU` 为 1；第二层更关键——**不能只靠 Benefit**！因为 Greedy Driver 是按工作队列（Worklist）逐个弹出 Op 尝试匹配的，如果队列先处理到 `Add` 节点，此时只有 `FuseMatMulBias` 能匹配上，它依然会先生成一个不带 ReLU 的 `top.fused_matmul(has_relu=false)`。
  > 为了保证无论遍历顺序如何都能收敛到最优融合状态，我额外补了一条**接力模式（`FuseFusedMatMulRelu`）**，专门把 `fused_matmul(has_relu=false) + relu` 继续吸收成 `fused_matmul(has_relu=true)`。同时每次改写都严格减少图中 Op 数量，天然保证重写系统一定终止、不会死循环。
- **面试官追问**：
  1. **追问 1**：你刚提到 `MatMul+Bias` 和 `Residual Add` 在 Top IR 里都是 `top.add`，如果网络里出现 `MatMul` 后面紧跟一个残差 `Add` 再接 `ReLU`，你的融合 Pattern 会不会误把残差加法当成 Bias 融进 MatMul 里？
     - *破局思路*：不会误融合。在 Pattern 里通过检查 `Add` 右操作数的 Rank 严格区分——1D 张量（`rank == 1`）才判定为 Bias 走 `FusedMatMul`，2D 张量（`rank == 2`）判定为残差相加，走优先级更低的 `FuseAddRelu` 生成 `top.fused_add_relu`。如果遇到 Bias 在左操作数的情况，前置可以加一个 Commutative Canonicalization Pattern 统一规范化。
  2. **追问 2**：如果遇到分支结构（比如 `MatMul` 或 `Add` 的结果既送给 `ReLU`，又送给另一条残差跳跃分支），你的融合规则怎么处理？
     - *破局思路*：必须对**被吸收的中间节点**严格检查 `hasOneUse()`，只要有多个消费者就拒绝融合，防止删掉旧 Op 导致 SSA 悬空，或被迫保留旧 Op 造成昂贵的 MatMul 重复计算；但**融合链末尾的 `ReLU` 允许有多处使用**（例如 `MiniMobileNet` 里一个 Block 输出同时喂给下一层 Expand 和跳跃连接），因此依然可以安全融合。

---

### Q5. 看你简历的性能表，O0 到 O1（开启图级融合）在两个模型上加速比只有 `1.11× ~ 1.17×`，远不如后面的 Tiling 和量化。你觉得这个收益符合预期吗？为什么图级融合在这里收益看起来不大？

- **考察意图**：考察对 **算子类型占比（Compute-bound vs Memory-bound）** 和 **Amdahl 定律** 的深刻洞察，避免候选人盲目吹捧优化数字。
- **参考回答**：
  > `1.11× ~ 1.17×` 的收益完全符合理论预期，恰恰证明了性能模型的合理性。因为算子融合的本质是**消灭中间激活张量在 DRAM 上的写回与重读**（把 `Bias` 和 `ReLU` 吸收进 MatMul 的片上 Epilogue），它只能优化 **Element-wise 访存开销**，并不会减少一丁点 MatMul 的计算量（MACs）或权重读取量。
  > 在 O0 Baseline 下，Tile 尺寸只有 `16×16×16`，此时 MatMul 自身的访存冗余和海量小 Tile 的启动开销占了绝对大头（总周期近 90%），所以消除 Bias 和 ReLU 的独立 DRAM 往返只能砍掉约 `10%~15%` 的流量和周期（`DeepResMLP` DRAM 从 `11,075 KB` 降到 `9,891 KB`，`MiniMobileNet` 从 `170.7 MB` 降到 `144.5 MB`）。反而如果你在已经做完 Tiling 和 INT8 量化之后再去测“关掉融合 vs 开启融合”，融合的相对收益占比会显著放大，因为此时 MatMul 变快了 20 多倍，任何多余的逐元素 DRAM 读写都会立刻变成显眼瓶颈。
- **面试官追问**：
  1. **追问 1**：工业界常说“算子融合并非越多越好”，什么情况下强行融合反而会导致性能退化（负优化）？
     - *破局思路*：① 在 GPU 上容易触发 **Register Spilling（寄存器溢出）** 和 Occupancy 下降；② 在 NPU 上，如果把多个需要大量独立输入或中间缓冲的算子硬融在一个片上任务里，会挤占宝贵的 SRAM 空间，被迫把主算子（如 MatMul）的 Tile 切得更小，导致算术强度下降、DRAM 流量反增；③ 多分支节点强行复制 Producer 重算时，若重算代价高于访存代价也会负优化。
  2. **追问 2**：除了你做的垂直融合（MatMul+Bias+ReLU、Add+ReLU），在 Transformer 或 MobileNet 里还常见哪些融合模式？比如水平融合（Horizontal Fusion）或者 QKV 合并怎么在 MLIR 里做？
     - *破局思路*：水平融合把共享同一输入 `X` 的多个独立投影（如 `Q/K/V` 三个 `MatMul`）沿输出通道 `N` 维拼接权重为一个大 `MatMul`（再做 Split/View），减少 `X` 的重复 DRAM 读取并增大 Tile 并行度；此外还有 `MatMul + Residual Add` 直接把残差加载作为累加器初始值（省掉一次独立 `VecOp` 读写）。

---

### Q6. 你的图级融合是在 Top 层（量化之前）做的，而量化依赖外部离线校准得到的 `calibration.json`。这里有一个很隐蔽的问题：融合之后中间节点都消失了，下游做量化时怎么知道融合算子该查哪一个张量的 Scale？

- **考察意图**：考察多 Pass 协同工作时的**元信息（Metadata / Debug Info / Calibration Name）一致性**，这是真正做过完整编译器链路的人才会踩过的实战坑。
- **参考回答**：
  > 这个问题非常关键，我在打通 O4 量化时确实重点处理过。离线校准脚本 `calibrate.py` 是对着**原始未融合的 ONNX 图**跑推理，把每个原节点的输出张量名和对应的 `max(|x|)/127` Scale 写入 `calibration.json`。
  > 当 `MatMul + Bias + ReLU` 融合为一个 `top.fused_matmul` 后，这个融合算子对外输出的张量在数值分布上等价于**原链路最末端的 `ReLU` 输出**（经过非负截断，动态范围与融合前的 `MatMul` 输出完全不同）。因此我在 `TopFusion` 每次改写时，都显式把链路**末端 Op（`relu` 或 `add`）的 `onnx.name` 属性继承给新的融合 Op**，并在 `--top-to-npu` 降级时继续透传这个属性。这样到了 `--npu-quantize` 阶段，查表命中的一定是融合后真实输出的校准 Scale，不会出现张冠李戴导致精度崩坏。
- **面试官追问**：
  1. **追问 1**：那如果网络里有某些融合后的算子，或者未来加入了某个图变换（比如插入了新的 Pad/Transpose/Reshape），在原始 `calibration.json` 里根本找不到对应的 `onnx.name` 怎么办？
     - *破局思路*：① 对于不改变数值范围的形状类 Op（Transpose/Reshape/Slice/Concat 除特殊情况外），Scale 可以直接沿数据流前向或后向透传；② 更规范的做法（如 TPU-MLIR）是在**完成等价图规范化/融合之后**再导出校准图去收集激活统计，或者在 IR 层直接做校准插桩，彻底消除前后图拓扑不一致的问题。
  2. **追问 2**：如果用户想做“量化感知融合”（比如某些敏感层不融合以保留 FP16 残差精度，或者先量化再融 Quantize/Dequantize），Pass 顺序怎么调整？
     - *破局思路*：将“纯代数等价的图融合（如 MatMul+Bias+ReLU）”放在量化前，而将“与量化相关的 Q/DQ 折叠、Requant 吸收”作为独立 Pass 放在量化之后；若需混合精度回退，则通过配置文件对指定层打标跳过融合或回退 FP16/FP32。

---

## 模块三：Layer 2 & Pass 2 — `--npu-quantize` 对称 INT8 PTQ 量化（4 题 · 20%）

### Q7. 为什么你把量化 Pass（`--npu-quantize`）放在 Layer 2（NPU Compute IR）而不是 Layer 1（Top Dialect）？另外，对称量化和非对称量化在 NPU 硬件执行和精度上各有什么优缺点？

- **考察意图**：考察 IR 分层归属感 + 量化数学公式到硬件微架构的映射能力（昇腾/地平线/TPU-MLIR 必考）。
- **参考回答**：
  > 量化放在 Layer 2（NPU Compute IR）是因为**量化策略高度绑定目标硬件能力**——例如硬件支持对称还是非对称、INT8 累加器是不是 INT32、Bias 是否在 Epilogue 走浮点域、Scale 是浮点乘法还是定点移位。把这些放进 Top Dialect 会污染硬件无关的计算图层；放在 NPU Compute IR 里，同一份 Top IR 可以面向不同 NPU 后端（比如 FP16 端、INT8 端、INT4 端）走不同的量化 Lowering。
  > 选择**对称量化（`zero_point = 0`）**主要是出于硬件效率权衡：对于矩阵乘 $(q_A - z_A)(q_B - z_B)$，非对称量化会多出三个交叉零点补偿项（$-z_B \sum q_A - z_A \sum q_B + K z_A z_B$），需要额外累加器或硬件预计算通路；而对称量化三项全为零，硬件只需最纯粹的 `INT8 × INT8 → INT32` 乘加阵列，而且 `ReLU` 和零填充的 `0.0f` 精确映射到整数 `0`，Scale 无需重算。它的代价是面对 ReLU 后全非负的激活分布时，负数半轴 `[-127, -1]` 被浪费了，有效位宽退化为 7-bit（128 级）。
- **面试官追问**：
  1. **追问 1**：既然知道 ReLU 后对称 INT8 浪费了一半量化级别，工业界通常怎么兼顾硬件简单和精度不浪费？
     - *破局思路*：权重继续保持对称 `INT8`（配合 Per-Channel 细粒度量化），而 ReLU 后的非负激活改用无符号 **`UINT8`（`[0, 255]`，`zero_point = 0`）**，既不用引入非零 `zero_point` 补偿项，又能把 256 个量化级吃满。
  2. **追问 2**：你的量化 Pass 是在 Tiling 之前跑的，这两个 Pass 顺序能互换吗？如果先 Tiling 再 Quantize 会发生什么？
     - *破局思路*：绝不能互换！因为 Tiling 的核心约束是 **SRAM 容量与元素字节数**（FP32 占 4B，INT8 占 1B）。必须先完成 Quantize 确定每个张量的真实物理位宽，Tiling 和后续 `Pin-A` 决策才能算出正确的 Tile Footprint——比如 `MiniMobileNet` 的 `K=512` 大层，FP32 下无法把 A 行带驻留在 128 KiB SRAM 里，但量化为 INT8 后切片缩小 4 倍，下游就能自动解锁 `Pin-A` 驻留复用！

---

### Q8. 在 MLIR 层面，你这个 `--npu-quantize` Pass 具体是怎么把整个函数的张量类型从 `tensor<...xf32>` 改写为 `tensor<...xi8>` 的？过程中遇到常量权重、函数输入输出和旧 Op 清理是怎么处理的？

- **考察意图**：考察 MLIR IR 改写实操功底（SSA 类型替换、常量编译期折叠、Use-Def 链安全删除，以及对比 `TypeConverter` 的取舍）。
- **参考回答**：
  > 我在 `NPUQuantizePass` 里采用的是**拓扑顺序的单遍前向重写 + 双映射表**方案，具体分四步：
  > 1. **入口插桩**：遍历函数 FP32 输入参数，在 Block 头部插入 `npu.quantize`，同时用 `qValue` 和 `qScale` 两个 `DenseMap` 记录「原 FP32 Value → 量化后 INT8 Value 与对应 Scale」的映射；
  > 2. **静态权重量化**：遇到 `MatMul` 的常量权重（`arith.constant`）时，直接在**编译期**扫描 `DenseFPElementsAttr` 计算 `max(|w|)/127`，量化并构造新的 `tensor<...xi8>` 常量，直接把权重文件体积砍掉 4 倍；
  > 3. **算子重建与属性挂载**：按程序顺序重建 `npu.matmul`、`npu.add`、`npu.relu` 的 INT8 版本，并把 `lhs_scale / rhs_scale / out_scale` 作为属性挂到 Op 上，同时保持 **1D Bias 为 FP32**（体积极小但对精度敏感，直接在 Epilogue 浮点域相加）；
  > 4. **出口还原与逆序清理**：在 `func.return` 前插入 `npu.dequantize` 保持函数外部 FP32 接口不变，最后**逆序遍历**待删除列表擦除已无 Use 的旧 FP32 Op——必须逆序删除，否则先删 Producer 会触发 MLIR 的 `operation destroyed but still has uses` 断言崩溃。
- **面试官追问**：
  1. **追问 1**：你这里是手写前向遍历 + `DenseMap` 改写，为什么没有用 MLIR Dialect Conversion 里的 `TypeConverter` + `UnrealizedConversionCastOp` 来做类型变换？
     - *破局思路*：在当前无控制流（单 BasicBlock DAG）的静态图里，单遍拓扑遍历 + `DenseMap` 非常直观可控，容易同时传递 `(Value, float scale)` 两个关联状态（而原生 `TypeConverter` 只能一对一映射 `Type`，除非把 `scale` 编码进 `mlir::quant::UniformQuantizedType` 类型本身）。但如果要支持含 `scf.if`/`scf.for` 控制流或多 Region 嵌套，改用 `quant.uniform<i8:f32, scale>` 类型 + `TypeConverter` 才是更标准的工业扩展方案。
  2. **追问 2**：如果同一个权重常量被两个不同的 `MatMul` 共享（Weight Sharing），你当前在遇到 `MatMul` 时就把原权重常量放进 `toErase` 列表并重新量化，会不会导致重复生成两份量化权重，甚至出现异常？
     - *破局思路*：非常敏锐的边界 Case！当前实现如果权重被共享，会重复量化并生成两份 INT8 常量（好在 `toErase` 里有 `use_empty()` 保护不会崩溃，但会浪费 DRAM 权重空间）。修复很简单：把已量化的 `arith::ConstantOp` 也缓存进 `qValue`/`qScale` 映射表，第二次遇到直接复用即可。

---

### Q9. 你的测试网络里都有残差跳跃连接（Residual Add），量化后两条分支的激活来自不同层、Scale 完全不一样，编译器和硬件指令层是怎么处理双分支不同 Scale 相加以及 INT8 乘加防溢出的？

- **考察意图**：考察对 ResNet / MobileNet 类多分支网络量化落地的核心难点，以及硬件定点数位宽设计的理解。
- **参考回答**：
  > 这块涉及两个关键的数值正确性保障。
  > 第一是 **MatMul 累加位宽**：两个 INT8 乘积最大是 $(-127)\times(-127)=16129$，只要规约维 $K \ge 3$ 用 INT16 就会立刻溢出，所以累加器 `C` 必须保持 **`INT32`（4 字节）**，即便 $K$ 到数万级也完全安全；因此在后续的 Tiling 和 SRAM 分配里，输出缓冲 `C` 在 INT8 模式下也严格按 4 字节/元素预留，直到最后一个 K-Tile（`is_last_k = true`）才在片上 Epilogue 完成 `C_int32 * (sA * sB) + bias_fp32 → ReLU → / sOut → clip(-127, 127)` 的重定量化写回。
  > 第二是 **双分支 Residual Add 的 Scale 对齐**：两条分支量纲不同，绝对不能把两个 INT8 直接相加。我在 `npu.add` 和底层 `npu.vec_op` 上同时保留了 `lhs_scale`、`rhs_scale` 和 `out_scale` 三个参数，在向量单元里先把两路 INT8 分别乘以各自 Scale 反量化到高精度浮点域完成加法和可选 ReLU，再除以 `out_scale` 重定量化为 INT8 输出。
- **面试官追问**：
  1. **追问 1**：你刚说 Epilogue 和 Residual Add 里都用了浮点乘法（`sA * sB / sOut`）做重定量化，但很多低成本端侧纯定点 NPU 没有高速浮点向量单元，真实芯片编译器是怎么消除这个浮点乘法的？
     - *破局思路*：采用 **定点乘法 + 算术右移（Fixed-Point Multiplier + Shift，即 `gemmlowp` / TFLite 方案）**——在编译期把实数倍乘系数 $M = (s_A \cdot s_B) / s_{\text{out}}$ 拆解为 $M \approx M_0 \cdot 2^{-n}$（$M_0$ 为 31-bit 定点整数），硬件只需一次整数乘 + 舍入右移即可完成 Requantization，彻底零浮点依赖。
  2. **追问 2**：如果遇到更复杂的非线性算子（比如 MobileNetV3 的 `HardSwish`，或者 Transformer 的 `Softmax`、`GELU`、`LayerNorm`），纯 INT8 下怎么编译落地？
     - *破局思路*：主要有两条工业路径：① **LUT（硬件查找表）**：对单输入逐元素非线性算子（GELU/Sigmoid/Swish），INT8 只有 256 个输入值，编译期直接预计算 256 项查找表下发给硬件查表指令；② **混合精度 / 分段多项式拟合**：对 `LayerNorm`、`Softmax` 这类对精度极度敏感且含规约的算子，通常采用 BF16/FP16 混合精度执行，或用硬件定制的定点逼近指令（如 I-BERT / 昇腾 Vector 专用指令）。

---

### Q10. 简历上你的 INT8 量化余弦相似度高达 `0.99958 / 0.99921`，但 Top-1 一致率是 `92%` 和 `95%`，你有没有分析过这 5%~8% 的 Top-1 差异是从哪来的？如果遇到含离群值（Outlier）的真实大模型或视觉模型，你这套 PTQ 方案怎么升级？

- **考察意图**：考察对量化指标的理性认知（`Cosine` 高不代表 `Top-1` 无损）以及 PTQ 进阶算法的深度积累。
- **参考回答**：
  > 余弦相似度达到 `0.999+` 但 Top-1 掉几个点，在随机初始化或类别边界接近的分类输出上非常常见——因为只要某条样本的 Top-1 和 Top-2 Logits 差值小于单步量化噪声（`0.5 * s_out`），排序就会翻转，即便整体向量夹角几乎重合。
  > 不过从编译器量化算法本身来看，我当前的方案确实还有很大提升空间：目前采用的是 **Per-Tensor MinMax 校准**，它的两个典型短板是：① 不同输出通道的权重方差可能相差十倍以上，共用一个 Scale 会让小幅值通道精度严重受损；② MinMax 对极端离群值（Outlier）极其敏感，一个异常点就会把整张张量的 Scale 拉爆。
  > 工程升级路径很清晰：第一步先给权重上 **Per-Channel（逐输出通道）量化**（只多存一个 1D Scale 向量，几乎零硬件开销）；第二步把激活校准从 MinMax 换成 **KL 散度（TensorRT 方案）或 Percentile（99.9% 截断）**，或者用 MSE 最小化搜索最优截断阈值；第三步对首尾敏感层开放**混合精度回退**（FP16/INT16）；若是针对 LLM 激活离群值，则需结合 **SmoothQuant / AWQ** 在编译器图变换阶段把激活平滑系数等价迁移到权重上。
- **面试官追问**：
  1. **追问 1**：如果在编译器里实现 SmoothQuant，需要修改你红框里的哪一层 IR 和哪些 Pass？
     - *破局思路*：在 Layer 1（Top Dialect）或量化前置图优化阶段，把 `Smooth` 缩放因子 $s_j$ 吸收进前一层 LayerNorm/Scale 的输出权重（除以 $s_j$），同时乘到当前层 `MatMul` 的权重列上（乘以 $s_j$）；对没有可吸收前置层的场景则插入极轻量的逐通道缩放算子，实现计算等价且零额外访存。
  2. **追问 2**：如果给权重做 Per-Channel 量化，你后端的 `npu.matmul_tile` 指令和 SRAM 布局需要改什么？
     - *破局思路*：`b_scale` 从单个标量属性变成长度为 `N` 的 1D 常量张量，在 `N` 维分块时像 `Bias` 一样按 `tn` 切片用 DMA 搬入 SRAM（仅占 `tn * 4B = 256B`），在 Epilogue 逐列相乘即可。

---

## 模块四：Layer 2 & Pass 3 — `--npu-tiling` SRAM 感知分块与复用决策（4 题 · 20%）

### Q11. 从性能表看，O1 → O2（开启 SRAM 感知 Tiling 和片上复用）带来了最猛的一次性能跃升——加速比从 `1.1×` 直接跳到 `5.7×`，DRAM 流量骤降 `4× ~ 4.8×`。你能结合你的目标硬件参数（128 KiB SRAM / 16 GB/s / 256 MACs），用 Roofline 算一笔账，解释一下 Tiling 的代价模型是怎么选出 `64×64×64` 的吗？

- **考察意图**：考察硬件 Roofline 建模能力、算术强度（Arithmetic Intensity）的数学推导，以及能否把指标变化精确算明白。
- **参考回答**：
  > 我们先算一下目标 NPU 的 Roofline 拐点（Ridge Point）：时钟 `500 MHz` 下，FP32 峰值算力是 `256 × 500M = 128 GMAC/s`，DRAM 峰值带宽 `16 GB/s`，所以 FP32 的计算访存比拐点是 **`128 / 16 = 8 MACs/Byte`**（INT8 峰值 `512 GMAC/s`，拐点高达 **`32 MACs/Byte`**）。
  > 对于单个 $(T_m, T_n, T_k)$ 的矩阵分块，不计复用时单块算术强度是：
  > $$\text{AI} = \frac{T_m T_n T_k}{(T_m T_k + T_k T_n) \cdot e} = \frac{T_m T_n}{(T_m + T_n) \cdot e}$$
  > 在 O0/O1 的 Naive `16×16×16` 下，FP32 的 $\text{AI} = \frac{16 \times 16}{32 \times 4} = 2\text{ MACs/Byte}$，远低于 `8` 的拐点，被死死锁在 Memory-Bound 区间，且每个小块只有 4096 次 MAC，固定的 DMA/Compute 启动开销（32/16 周期）占比极高。
  > 而 `--npu-tiling` 在硬件原生上限 `64³` 内遍历候选分块，以 **最大化 AI 为第一目标、Tile 体积为次级排序**，并确保双缓冲 Footprint 不超 `128 KiB` SRAM，最终选出 `64×64×64`：此时 FP32 的 $\text{AI}$ 跃升 4 倍到 **`8 MACs/Byte`** 刚好踩上 Roofline 拐点，单块计算量放大 **64 倍**把固定启动延迟彻底摊薄，再叠加跨 `N`-Tile 的 `Pin-A` 复用进一步砍掉输入 `A` 的重复读取，所以 O2 端到端直接提速 5 倍以上、DRAM 流量暴降 4 倍多。
- **面试官追问**：
  1. **追问 1**：注意你刚才公式里的 $\text{AI}$ 其实只和 $T_m, T_n$ 有关，跟 $T_k$ 约掉了！那你的代价模型是怎么决定 $T_k$ 选 `64` 而不是 `32` 或 `16` 的？
     - *破局思路*：因为 $T_k$ 越大，单次 DMA 搬运的连续突发长度越长、`dma_setup_cycles`（32 周期）和 `compute_setup_cycles`（16 周期）被摊薄得越彻底，同时也能减少 `K` 维循环迭代与指令发射次数；所以代价函数采用 `AI * 1e6 + Tm * Tn * Tk`，在相同 `AI` 下优先选最大 `Tk` 体积（前提是放得进 SRAM 双缓冲）。
  2. **追问 2**：如果遇到非 2 的幂次或者非对齐的奇葩矩阵尺寸（比如 `M=100, K=130, N=77`），你现在固定在 `{64, 32, 16}` 里搜，尾块（Tail Tile）会有严重利用率损失，工业级编译器怎么优化？
     - *破局思路*：① 尾块动态裁剪 `curM = min(tm, M - m0)` 避免越界；② 搜候选 Tile 时加入能整除或最小化 `ceil(M/tm)*tm - M` Padding 浪费的惩罚项（Wave Quantization / Tile Efficiency），避免出现 `65` 切成 `64 + 1` 导致第二块几乎空转的极端低效情况。

---

### Q12. 我注意到架构图里 `--npu-tiling` 输出的还是 Tensor SSA 形态（只是挂了 `tile_m/n/k = 64³` 和 `reuse_mode = stationary_a` 这样的决策属性），并没有像 MLIR `Linalg` 那样直接生成 `scf.for` 嵌套循环和 `tensor.extract_slice`。你为什么这样设计？有什么优缺点？

- **考察意图**：考察对 MLIR **声明式属性驱动（Attribute-driven / Schedule Separation）** vs **显式循环 IR（SCF/Affine）** 两种编译器工程范式的深度权衡。
- **参考回答**：
  > 这是我刻意做的一个架构取舍——类似 Halide/TVM 的**计算与调度分离**以及 TPU-MLIR 的元信息传递思路。在 `--npu-tiling` 阶段只负责“做决策”（通过硬件配置和代价模型算出每个算子的最优分块尺寸与复用模式，标注在 Op 属性上），而不急着拆成显式循环，好处有三点：
  > 1. **IR 极度简洁、解耦清晰**：Tiling Pass 专注代价搜索，LowerToCmd Pass 专注物理地址映射与指令排布，两者都可以独立做单元测试和替换策略（比如切 `naive` / `optimized` 模式只需改属性）；
  > 2. **方便全局跨算子分析**：如果过早把每个算子都展开成三层 `scf.for` 和切片，整张计算图的结构瞬间变得极其碎片化，后续要做跨算子分析或整体 DRAM 规划反而更难看清拓扑；
  > 3. **直接贴合粗粒度 NPU**：端侧 NPU 往往没有通用硬件循环分支，本来就要把小规模 Tile 循环完全静态展开成线性指令队列（Command Buffer）。
  > 当然它的**局限性**也很明显：一旦未来要支持**动态 Shape**（编译期不知道 `M/N/K` 大小，无法静态展开指令）或者**跨算子循环融合（Loop Fusion / Layer Group）**，只靠 Op 属性就不够表达循环嵌套关系了，必须引入结构化控制流（如 `scf.for` / `linalg` + `Transform Dialect`）或专门的 Group Region 来显式建模循环体。
- **面试官追问**：
  1. **追问 1**：你刚提到了 MLIR 的 **Transform Dialect**，能简单说说它和传统 C++ 写一个 `NPUTilingPass` 相比解决了什么痛点？
     - *破局思路*：传统 C++ Pass 把变换顺序和参数硬编码在编译器代码里，换一个模型或硬件参数调优就得重新编译 C++；Transform Dialect 把 Tiling/Fusion/Vectorization 等调度原语本身也建模为可组合的 IR（Schedule IR），支持外部按算子精准施加不同变换策略，非常适合 Auto-tuning 和面向特定大算子的精细化调度。
  2. **追问 2**：如果未来引入静态循环指令（比如 NPU 硬件支持 `LOOP_BEGIN / LOOP_END` 寄存器循环来压缩 Command Buffer 体积），你的 Command IR 怎么扩展？
     - *破局思路*：在 Command IR 里引入带 Region 的循环 Op（如 `npu.loop`），配合步长递增的基址偏移表达式，把静态展开的数千条重复 Tile 指令折叠回几十条带偏移步进的硬件循环指令，大幅降低指令缓存（I-Cache）压力。

---

### Q13. 架构图里显示你的片上复用策略是 `reuse_mode = stationary_a`（Input-Stationary）。矩阵乘有 Output-Stationary、Input-Stationary、Weight-Stationary 三种经典数据流，你为什么选了现在这套组合？在什么矩阵形状下 `stationary_a` 会彻底失效？

- **考察意图**：考察硬件数据流（Dataflow）选型的底层逻辑，以及候选人是否清楚自己方案的边界缺陷（非常加分！）。
- **参考回答**：
  > 实际上我用的是**双层混合数据流**：最内层 `K` 维循环采用 **Output-Stationary**（让 4 字节累加器 `C` 常驻片上 SRAM 直到整个 `K` 维规约结束，既避免昂贵的 4 字节部分和反复写回 DRAM，又保证 Bias/ReLU/Requant Epilogue 能在片上一次性融合完成）；在外层 `M → N → K` 的遍历中叠加 **Input-Stationary（`Pin-A`）**——当 `numN > 1` 且整条 `A` 行带（`numK` 个 `A` 切片）能放进 SRAM 时，只在 `nIdx == 0` 时加载一次 `A`，跨所有 `N`-Tile 复用，把 `A` 的 DRAM 读取直接除以 `numN`。
  > 这套策略在宽输出层（比如 `MiniMobileNet` 的 Expand 层 `64→512`、`128→512`，`numN = 8`）收益极大，但它在两种场景下会失效：
  > 1. **`K` 很大导致放不下**：例如 FP32 下 `K=512`（`numK=8`），整条 `A` 行带要 `128 KB`，加上 `C` 和 `B` 超过了 `128 KiB` SRAM，只能退回流式加载；
  > 2. **`M >> N` 且 `numN == 1` 的瘦长输出层**：例如 `MiniMobileNet` 的 `Project` 层 `[1024, 256] × [256, 64]`，此时 `numN = 1` 根本触发不了 `Pin-A`，反而仅 `64 KB` 的权重矩阵 `B` 被沿 `M` 维重复加载了 16 次！
  > 下一步最直接的优化就是在 Tiling 代价模型里自动二选一：当 `numM > numN` 且 `B` 列带放得进 SRAM 时，把外层循环顺序切为 **`N → M → K` 并启用 `stationary_b`（Weight-Stationary）**，把这种层的权重流量直接再砍一个数量级。
- **面试官追问**：
  1. **追问 1**：如果既放不下整条 `A` 行带，又放不下整条 `B` 列带，只能放得下 2 个 `A` 或 2 个 `B`，还有没有办法提升片上复用率？
     - *破局思路*：做**二层分块（L2/SRAM Blocking 或 Register-style Micro-tiling / Swizzling）**，比如用 Snake/Z-order（Hilbert/Swizzle）遍历 `(m, n)` 网格，或者在 SRAM 允许下同时缓存 `2×1` 或 `1×2` 个输出块，让同一个加载上来的 `B` 切片复用给两个相邻的 `M`-Tile。
  2. **追问 2**：你的 `DeepResMLP` 里 `M=64`（只有 1 块），`MiniMobileNet` 里 `M=1024`（16 块），这两种网络的数据复用特征有什么本质区别？
     - *破局思路*：`DeepResMLP` 属于小 Batch 场景，算术强度瓶颈主要卡在权重 `B` 无法跨多个 `M` 复用，因此 `Pin-A` 几乎把激活复用吃到了极致；而 `MiniMobileNet` 的大 `M`（空间像素数 `32×32=1024`）意味着权重 `B` 天然具备极高的复用潜力（16×），这也是为什么引入 `Weight-Stationary` 对视觉/大 Batch 模型收益尤为突出。

---

### Q14. 你的 Pass 3（Tiling）和 Pass 4（LowerToCmd 里的双缓冲异步 DMA）之间存在典型的 **Phase Ordering（阶段耦合）** 问题：Tiling 阶段如果为了最大化算术强度把 128 KiB SRAM 塞得满满当当，到了 Pass 4 开双缓冲放不下怎么办？你是怎么解耦或者协同的？

- **考察意图**：考察编译器架构设计中非常真实的 **Pass 间耦合与契约（Contract）设计** 能力。
- **参考回答**：
  > 这是一个非常经典的 Phase Ordering 问题。如果 Tiling 贪心地按单缓冲把 SRAM 吃满到 `120 KiB`，下游开 Ping-Pong 双缓冲时就会因为超限被迫回退成单缓冲，得不偿失。
  > 我采用了**“上游保守预留 + 下游动态决策”**的协同机制：
  > - 在 Pass 3（`--npu-tiling`）搜最优 `(tm, tn, tk)` 时，约束公式强制按**双缓冲最坏情况预留空间**：`align(C_4B) + align(Bias_4B) + 2 * (align(A) + align(B)) <= 128 KiB`，保证只要选出的 Tile 合法，下游开启双缓冲时就一定有合法的落盘方案；
  > - 在 Pass 4（`--npu-lower-to-cmd`）实际排布 SRAM 时，根据命令行是否真的开启了 `double-buffer` 以及当前层的实际 `numK` 和 `numN`，动态判定能不能同时满足 **`Pin-A + Double-Buffer B`**（只需给 `B` 开 2 份、`A` 开 `numK` 份），放不下时自动降级为流式 **`Double-Buffer A + Double-Buffer B`**，绝不让 SRAM 越界，所有 CTest 回归也都严格断言 `sram_peak_bytes <= 131072`。
- **面试官追问**：
  1. **追问 1**：你刚说 Pass 3 无论 Pass 4 开不开双缓冲，都强行预留了 `2 * (A + B)` 的双缓冲空间。那如果用户在某个只跑单缓冲（或者 `numK == 1` 根本无法做 K 维双缓冲）的场景下，岂不是白白浪费了一半 SRAM 空间、错失了更大的 Tile？
     - *破局思路*：确实如此！在当前 `native_tile = 64³` 的硬件上限下，`64³` 即使预留双缓冲也只需要 `80.25 KB <= 128 KB`，没有造成 Tile 降级；但若换到更大原生阵列（如 `128×128`）或更小 SRAM（如 `64 KiB`）的硬件上，应该把 `enable_double_buffer` 参数或更完整的“单缓冲大块 vs 双缓冲中块”总周期代价模型放进联合搜索（Joint Optimization），按预估 Cycle 最小而不是只看静态 AI 做选择。
  2. **追问 2**：如果 Pass 3 已经决定了 `tile_m/n/k`，而 Pass 4 需要根据 `Pin-A` 决定是否把 `K` 维所有 `A` 切片塞进 SRAM，你有没有考虑过在 `Pin-A` 差一点点放不下时，稍微缩小一点 `tm` 或 `tk` 来换取 `Pin-A` 触发？
     - *破局思路*：这是一个极好的进阶优化点！例如 `K=512` 在 FP32 下 `64×64` 放不下 `Pin-A`（需 `176 KB > 128 KB`），但如果把 `tm` 降为 `32`，`8` 个 `A` 切片只需 `64 KB`，总占用 `8 + 0.25 + 64 + 32 = 104.25 KB <= 128 KB`，就能立刻解锁 `Pin-A` 把 `A` 的 DRAM 流量砍半以上！把 `Pin-A` 纳入 Tiling 的联合代价搜索（而非二阶段拍脑袋）正是工业级 Cost Model（如 AutoTVM / Ansor / 昇腾 Tiling 引擎）的核心价值。

---

## 模块五：Layer 3 & Pass 4 — `--npu-lower-to-cmd` 内存分配、Pin-A 与双缓冲异步 DMA（4 题 · 20%）

### Q15. 进入 Layer 3（`--npu-lower-to-cmd`）后，你需要同时管理片外 DRAM 和片上 128 KiB SRAM 两级物理地址。能具体讲讲你的 DRAM 和 SRAM 内存规划是怎么做的吗？有没有做基于生命周期（Liveness Analysis）的内存复用？

- **考察意图**：考察静态内存规划（Memory Planning / Tensor Arena）这一 NPU 编译器核心模块，看候选人是否清楚自己做了什么、没做什么、以及标准工业算法怎么写。
- **参考回答**：
  > 我把两级内存的规划职责拆得很清楚：
  > - **片上 SRAM（128 KiB，64B 对齐）**：由于当前算子之间是顺序执行、中间激活落回 DRAM，每个算子在进入执行时都独享整块 `128 KiB` SRAM，从偏移 `0` 开始按 **`[C 累加器] [Bias] [A 区域 (Pin-A 或 Ping-Pong)] [B 区域 (Ping-Pong)]`** 连续线性排布，每块严格做 64 字节对齐，算子结束立刻全部归还，因此算子间的 SRAM 是 100% 复用的，并实时追踪 `sram_peak_bytes` 确保绝不越界。
  > - **片外 DRAM**：目前版本为了保证调试可观测性（每个张量有唯一独立偏移便于和 Golden 逐层比对），用的是简单的 **Bump-Pointer 线性递增分配**（64B 对齐），还没有在 DRAM 侧做死亡张量的空间回收复用。
  > 如果要在工业场景下压低峰值显存（Peak DRAM），我会基于拓扑序计算每个中间张量的 **Liveness Interval `[first_def, last_use]`**，把内存规划转化为区间装箱/图着色问题，用 **Greedy-by-Size-Ordered（类似 TFLite Tensor Arena）** 或 Best-Fit 算法复用生命周期不相交的中间张量地址，粗略估算可以把 `MiniMobileNet` 的中间激活 DRAM 峰值压低 50% 以上。
- **面试官追问**：
  1. **追问 1**：你刚说按 `Greedy-by-Size-Ordered` 做静态内存规划，如果遇到残差网络（Residual Skip）跨越多层存活的长生命周期张量，或者有内存对齐碎片，这种贪心算法会出现什么问题？怎么改进？
     - *破局思路*：长生命周期张量如果夹在内存池中间，容易造成外部碎片（External Fragmentation），导致后续大张量塞不进去、Peak 被拉高。改进方法：按“尺寸优先 + 生命周期长度辅助排序”把长生命周期大张量尽量贴边（低地址或高地址）放置，或者引入 **Simulated Annealing / Hill Climbing** 对分配顺序微调，甚至结合 **Rematerialization（重计算）** 释放超大廉价激活。
  2. **追问 2**：为什么要严格做 **64 字节对齐**？如果不对齐，在真实 NPU 硬件上会发生什么？
     - *破局思路*：① 硬件 DRAM 控制器和 AXI/DMA 突发传输（Burst）通常按 64B Cacheline 宽度对齐，非对齐地址会触发两次内存事务（Unaligned Split Transaction），导致有效带宽腰斩；② 片上 SRAM 往往由多 Bank 组成且向量/矩阵单元要求地址对齐到向量位宽，非对齐轻则触发 Bank 冲突停顿，重则直接触发硬件总线对齐异常（Bus Fault）。

---

### Q16. 你的双缓冲异步 DMA（`npu.dma_load(async)` + `npu.wait`）具体是如何排布软件流水线（Software Pipelining）的？在计算引擎和 DMA 引擎并行运行时，怎么保证不会发生 RAW（读后写/写后读）和 WAR（读后覆写）数据冒险？

- **考察意图**：考察对 **软件流水线（Prologue / Steady-State / Epilogue）** 和 **并发同步原语 / 数据冒险（Data Hazard）** 的精准掌控，这是 NPU 后端调度最硬核的问题之一。
- **参考回答**：
  > 针对每个 `(m0, n0)` 输出块内沿 `K` 维展开的规约循环（当 `numK >= 2` 时），我生成的是标准的 **Prologue + Steady-State + Epilogue** 异步双缓冲流水线，片上为流式加载的缓冲开辟两套 Bank（通过 `kIdx & 1` 在 Bank 0 和 Bank 1 之间 Ping-Pong 切换）：
  > 1. **Prologue**：循环开始前，先异步发射 `k = 0` 的 `npu.dma_load(async=true)`（如果是 `Pin-A` 且 `nIdx > 0` 则只预取 `B`，否则同时预取 `A` 和 `B`），拿到唯一递增的 `event_id`；
  > 2. **Steady-State**：在迭代 `k` 中，先插入 `npu.wait(curr_events)` 等待第 `k` 块数据就绪，**紧接着立刻异步预取第 `k+1` 块到另一组空闲 Bank**，然后马上发射 `npu.matmul_tile` 计算第 `k` 块——这样在矩阵单元算第 `k` 块的同时，DMA 引擎在后台并行搬运第 `k+1` 块；
  > 3. **Epilogue**：到 `k == numK - 1` 时不再预取，设置 `is_last_k = true` 完成片上 Epilogue 并同步 `dma_store` 写回 DRAM。
  > 关于并发冒险：
  > - **RAW（写后读）冒险**由编译器显式插入的 `npu.wait(event_id)` 严格保证，确保 DMA 写完 Bank 后计算单元才能读；
  > - **WAR（读后覆写）冒险**发生在预取 `k+2` 要复用 `k` 用过的同一个 Bank 时——必须确保第 `k` 拍的计算已经彻底读完该 Bank！当前在虚拟 NPU 架构中由硬件读完成门控（仿真器中通过 `sram_read_done[addr]` 建模）保证；如果落地到没有硬件地址互锁的真实 NPU（如部分 VLIW/TPU 架构），编译器还必须反向生成 **`compute_done` 事件**，在预取 `k+2` 的 `dma_load` 前显式插入 `wait(compute_done[k])`（类似双边信号量 / Ascend C 的 `TQue` 队列 `AllocTensor/FreeTensor` 机制）。
- **面试官追问**：
  1. **追问 1**：你刚提到当前 `dma_store` 写回 `C` 是同步阻塞的，如果我想连 `dma_store` 也隐藏掉（算下一个 `(m, n)` 块的同时把上一个块写回 DRAM），指令流水和 SRAM 布局要怎么改？
     - *破局思路*：在 SRAM 中把输出累加器 `C` 也扩展为 **双 C 缓冲（`C_ping` / `C_pong`）**（FP32/INT32 需多占 `16 KB`，仍在 `128 KiB` 预算内），前一个 `(m, n)` 块算完后发射异步 `dma_store(C_ping, async=true, ev_store)`，紧接着立刻 `zero(C_pong)` 开始算下一个 `(m, n)` 块，直到两拍之后再复用 `C_ping` 前插入 `wait(ev_store)` 防止 WAW/WAR 冒险。
  2. **追问 2**：你的双缓冲目前只在单个 `(m, n)` 块的 `K` 维循环内预取，如果某层 `K <= 64`（`numK == 1`），岂不是整个层完全没法重叠 DMA 和计算？怎么破？
     - *破局思路*：做**跨 `(m, n)` 块的全局软流水（Flatten `(m, n, k)` 三维任务流为统一的一维 Tile 序列）**！把当前 `(m, n)` 最后一个 `K` 块的计算，和下一个 `(m, n+1)` 第一个 `K` 块的预取重叠起来，就能彻底消灭 `numK == 1` 时的流水线排空与气泡（Pipeline Bubble）。

---

### Q17. 【反直觉指标深挖】我看你简历上的性能表，有个非常反直觉的现象：在 `DeepResMLP` 和 `MiniMobileNet` 上，开启双缓冲（O3, FP32）时 DMA 掩盖率高达 `60.8% / 48.4%`，MAC 利用率 `70.2% / 61.7%`；怎么一开启 INT8 量化（O4），DMA 掩盖率反而掉到了 `47.8% / 37.5%`，MAC 利用率也降到了 `59.3% / 51.8%`？这不会是你的量化或者流水线写出了 Bug 吧？

- **考察意图**：**资深面试官最爱用的“数据挑刺杀手锏”**！专门拿指标里下降的副指标来考验你是否真的理解底层周期账、是否自己亲手调过性能。
- **参考回答**：
  > 这不是 Bug，反而是非常符合硬件物理规律的现象，我可以当场把周期账算出来：
  > 1. **计算与搬运的耗时配比变了（固定开销占比飙升）**：在 FP32（O3）下，一个 `64³` Tile 的计算耗时是 `16 + 262144/256 = 1040` 周期，加载两块 `16 KB` 数据是 `2 × (32 + 512) = 1088` 周期，**计算和 DMA 几乎 1:1 完美匹配**，掩盖窗口最大！切到 INT8（O4）后，MAC 吞吐翻 4 倍，计算降到 `16 + 256 = 272` 周期，单块 `4 KB` 加载降到 `32 + 128 = 160` 周期——原本微不足道的固定启动延迟（`dma_setup = 32`、`compute_setup = 16`）占比直接翻了 4 倍，直接压低了有效 MAC 利用率；
  > 2. **不可重叠的同步操作占比大幅上升**：O4 新增了入口 `npu.quantize` 和出口 `npu.dequantize` 两个同步向量算子，同时网络中的残差 `VecOp` 以及每块算完后的 **`DMA_STORE` 都是同步阻塞的**（单 `C` 缓冲无法重叠写回）。当核心 MatMul 暴速 4 倍后，这些同步尾部操作在总周期和总 DMA 里的占比显著拉高，直接拉低了整体 `Overlap%`；
  > 3. **“好优化吃掉了可重叠分母”的效应**：在 `MiniMobileNet` 的 `K=512` 层里，INT8 模式下自动解锁了 FP32 放不下的 **`Pin-A` 驻留**，原本能和计算重叠的大块异步 `A` 加载直接被彻底消灭了，导致剩下来的总 DMA 里不可重叠的同步加载/写回占比升高，因此比例数字下降，但绝对延迟其实又猛降了 **3.3×+**！
- **面试官追问**：
  1. **追问 1**：你刚说 `MiniMobileNet` 的 O3 掩盖率（`48.4%`）本来就比 `DeepResMLP`（`60.8%`）低不少，这又是为什么？
     - *破局思路*：一是因为 `MiniMobileNet` 有两层 Expand 层的输入通道 `K=64`（`numK == 1`），当前 K 维内双缓冲无法对 `numK == 1` 的层做异步预取；二是 `MiniMobileNet` 包含 2 处超大的 `[1024, 64]` / `[1024, 128]` 同步残差 `VecOp`，拉高了不可重叠的同步搬运占比。
  2. **追问 2**：基于你刚才的分析，如果要把 O4（INT8）下的 MAC 利用率从 `59%` 再往上推到 `80%+`，按优先级你会先改哪三件事？
     - *破局思路*：① 跨 `(m, n)` 块的全局异步预取（解决 `numK == 1` 气泡）；② 双 `C` 缓冲异步 `DMA_STORE`（把写回藏进下一块计算里）；③ 把残差 `Add` 融进前一层 `MatMul` 的 Epilogue（省掉独立同步 `VecOp` 的整张激活读写）。

---

### Q18. 你简历里特意强调 `MiniMobileNet` 单层激活达到 `2.0 MiB`，是片上 `128 KiB` SRAM 的 16 倍。一方面，你现在的编译器是怎么把这个超大张量安全塞进 128 KiB SRAM 的？另一方面，这 2.0 MiB 中间特征图现在每一层都要写回 DRAM 再读回来，如果在真实端侧芯片（比如 TPU-MLIR）上想把这 2.0 MiB 彻底留在片上、不落 DRAM，你的编译器需要引入什么级别的优化？

- **考察意图**：考察对端侧 NPU 杀手级优化——**跨层片上融合（Layer Group / Inter-Op Fusion）** 的架构理解。
- **参考回答**：
  > 在当前版本里，面对 `[1024, 512]`（`2.0 MiB`）这种 `16× SRAM` 的大层，编译器是通过**三维分块 + 动态回退机制**保证安全落盘的：首先 Tiling 把 `[1024, 512] × [512, 128]` 切成 `16 × 2 × 8 = 256` 个 `64×64×64` 子块；接着在 Lowering 时计算 `Pin-A` 所需空间——FP32 下 `Pin-A` 需要 `16(C) + 0.25(Bias) + 8×16(A) + 2×16(B) = 176.25 KB > 128 KB`，于是自动放弃 `Pin-A`，安全降级为流式双缓冲（仅占 **`80.25 KB`**）；到了 INT8 下，切片体积缩小 4 倍，`Pin-A + DB` 仅需 **`56.25 KB`**，又自动重新解锁驻留复用。
  > 但如您所说，目前相邻两层（例如 MobileNetV2 倒残差块里的 `Expand [1024, 512]` 紧接 `Project [1024, 128]`）之间，那 `2.0 MiB` 膨胀激活依然经历了一次完整的 DRAM 写回与重读。要彻底消灭它，必须引入 TPU-MLIR 标志性的 **Layer Group（跨层 SRAM 融合 / 行带流水线）**：
  > 1. **在 Layer 2 增加一个 Group 划分 Pass**（通常用动态规划寻找总 DRAM 流量最小的切分点），把 `Expand → Project` 圈进同一个 `npu.group` Region；
  > 2. **统一沿 `M`（空间行）维切分**：每次只算 `Expand` 输出的 `[tm, 512]` 一小条行带（INT8 下比如 `tm=32` 仅 `16 KB`），**直接留在 SRAM 里作为 `Project` 层的输入 `A`**，算完立刻输出 `[tm, 128]` 写回 DRAM；
  > 3. **约束校验**：整个 Group 内需要同时容纳两层活跃缓冲以及跨分支的 Skip 连接（若含残差），一旦 SRAM 放不下则通过 DP 切开 Group。这一招可以直接把倒残差块最大的膨胀特征图 DRAM 流量降为零。
- **面试官追问**：
  1. **追问 1**：如果在视觉 CNN 里，两个相邻层中间夹着一个 `3×3 Depthwise Conv`（有空间感受野/Halo 重叠），做 Layer Group 按行切分时会遇到什么麻烦？怎么算输入切片坐标？
     - *破局思路*：存在 **Backward Slice 坐标反推（Halo / Overlap）** 问题——输出切 `[h_start, h_end]` 时，经过 `3×3` 卷积反推所需的输入行范围会上下各膨胀 1 行（`[h_start - 1, h_end + 1]`），多层叠加会导致边界重复计算（Recomputation）增多，需要通过依赖分析计算每层的精确 Slice 窗口，并用代价模型权衡“边界重算开销”与“省下的 DRAM 流量”。
  2. **追问 2**：`MiniMobileNet` 峰值激活大 16 倍，我看你表里它在 O3 的峰值 SRAM（`80.2 KB`）怎么反而比 `DeepResMLP`（`112.2 KB`）还低？
     - *破局思路*：因为片上 SRAM 峰值取决于**单个活跃算子的片上 Tile 组合**，而不是整张张量大小。`DeepResMLP` 里 `K=256 (numK=4)` 在 FP32 下恰好能触发 `Pin-A + DB`（`16 + 0.25 + 4×16 + 2×16 = 112.25 KB`）；而 `MiniMobileNet` 的 `K=512 (numK=8)` 层在 FP32 下触发不了 `Pin-A`（`176 KB > 128 KB`），自动退回流式双缓冲（`16 + 0.25 + 2×16 + 2×16 = 80.25 KB`），所以峰值反而更低。

---

## 模块六：4D Conv2D Tiling、Overlap 数学推导、片上 Halo 行复用与外置大权重（4 题 · 16%）

### Q19. 【白板手推题】你在简历里实现了 4D `Conv2D` 的空间分块与 `VGG-11 Features`（单层激活 `98× SRAM`）。我现在直接在白板上考你：当输出特征图切出一个块 `H ∈ [h0, h1), W ∈ [w0, w1)` 时，怎么精确反推 DRAM 输入区间、片上硬件补零行数、以及相邻两块的 Overlap 重叠量？如果同时切 H 和 W，为什么你们的代价模型宁可优先「整行切 H（`Tw = Wo`）」？

- **考察意图**：考察是否真正亲手写过 4D 卷积地址反推与 Overlap 代价分析（背概念的人一上白板写边界裁剪立刻露馅）。
- **参考回答**：
  > 设卷积核 `(Kh, Kw)`、步长 `(sh, sw)`、填充 `(ph, pw)`、扩张率 `(dh, dw)`，等效核高 $K_h^{\text{eff}} = (K_h - 1) d_h + 1$。对输出半开区间 `[h0, h1)`（W 维完全对称）：
  > 1. **逻辑输入区间（含虚拟补零坐标）**：$h_{\text{raw0}} = h_0 \cdot s_h - p_h$，$h_{\text{raw1}} = (h_1 - 1) \cdot s_h + K_h^{\text{eff}} - p_h$；
  > 2. **裁剪到合法 DRAM 范围**：$h_{\text{in0}} = \max(0, h_{\text{raw0}})$，$h_{\text{in1}} = \min(H_i, h_{\text{raw1}})$，只搬运真实存在的行；
  > 3. **硬件片上零填充（0 DRAM 流量）**：$\text{pad}_t = \max(0, -h_{\text{raw0}})$，$\text{pad}_b = \max(0, h_{\text{raw1}} - H_i)$，由 `npu.dma_load_3d` 写入 SRAM 时直接填零；
  > 4. **相邻切缝 Overlap**：Tile 0 上界 $h_{\text{raw1}}^{(0)}$ 减 Tile 1 下界 $h_{\text{raw0}}^{(1)}$，恰好等于 **$\text{overlap}_h = \max(0, K_h^{\text{eff}} - s_h)$**（比如 `5×5/s2` 为 3 行、`3×3/s1` 为 2 行、`3×3/s2` 为 1 行、`1×1` 和 `MaxPool 2×2/s2` 为 0 行）。注意整图外圈 padding 不产生重读，只有内部切缝才会重叠。
  > 至于为什么优先**整行切 H（`Tw = Wo`）**、尽量不切 W，核心有三笔账：
  > - **避免四角二次冗余**：切成 $N_h \times N_w$ 块时，额外搬运的 Halo 面积是 $(N_h-1)\text{ovl}_h W_i + (N_w-1)\text{ovl}_w H_i + (N_h-1)(N_w-1)\text{ovl}_h\text{ovl}_w$——双向切缝让四个交点被重复搬运 **4 次**！
  > - **保持 NCHW 行内连续 Burst**：不切 W 让每一行在 DRAM 里完全连续，最大化 DMA 突发效率；
  > - **直接解锁 O3 片上 Halo Line-Buffer Reuse**：只有整行切 H 时，上一块末尾的 `overlap_h` 行才天然连续驻留在 SRAM 尾端供下一块零 DRAM 复用！
- **面试官追问**：
  1. **追问 1**：你刚才说优先整行切 H，那如果遇到超高分辨率大图（比如 `4K` 图像 `W=3840`），哪怕 `Th=1`、单行输入+输出也放不进 `128 KiB` SRAM，必须切 W 怎么办？你们的代码支持切 W 吗？
     - *破局思路*：支持！当整行切 H 放不下（或者像 `VGG-11 Conv2` `112×112, 64→128` 同时切 H/W 能保住 Weight-Stationary 省下巨额权重重读时），代价模型会自动允许 `Tw < Wo` 双向切分，`NPULowerToCmd` 同样按对称公式计算 `w_in0/w_in1/pad_l/pad_r`；而且如果真要优化 `4K` 切 W 的垂直切缝，还可以把外层循环改成沿 W 维做 **Column Halo Buffer**，或者转 `NHWC` + 块状扫描。
  2. **追问 2**：对称 INT8 量化下，硬件零填充填 `0` 是准确的；如果换成**非对称 INT8（`zero_point != 0`）**，你们的 `dma_load_3d` 硬件补零会出什么 Bug？怎么改？
     - *破局思路*：非对称量化中浮点 `0.0f` 对应的量化整数是 `zero_point`（而非 `0`）！如果硬件还是填 `0`，边界像素就会被错误地当成 `-zero_point * scale` 导致边缘亮/暗伪影。必须给 `npu.dma_load_3d` 增加一个 `pad_value` 属性（填 `zero_point` 字节），这也反向印证了对称量化对端侧视觉 NPU 硬件的极简友好性。

---

### Q20. 【反直觉指标深挖】我看你简历上的 `MiniConvNet` 表格有个极度扎眼的数字：O0/O1 时 Halo 冗余率是 `15.6%`，怎么开了你号称“最优 4D Tiling”的 O2 之后，Halo 反而暴涨到了 **`39.5%`**？然后 O3 又一下子掉成 **`0.0%`**？另外 `VGG-11` O3/O4 怎么没归零，还剩 `17.5%`？

- **考察意图**：**杀手级数据挑刺题**——专门测试候选人是否真正看懂了自己代价模型的权衡逻辑，以及是否明白「局部副指标恶化换全局周期最优」和「Pass 3 与 Pass 4 协同」。
- **参考回答**：
  > 这个 `15.6% → 39.5% → 0.0%` 的过山车恰恰是整个 4D 编译器最精彩的设计体现：
  > 1. **为什么 O2 故意容忍 `39.5%` 的输入 Halo？** 看峰值层 `c2_out`（`32→64, 34×34, 3×3/s1`）：它的整组 FP32 权重占 `72.0 KB`。O0 朴素 `16×16` 双向切分把权重反复重读了多次；而 O2 的代价模型算过总账——在 `128 KiB` 里把 **`72.0 KB` 权重一次性常驻（Weight-Stationary）** 省下的权重 DRAM 流量，远远大于把剩下 `~53 KB` 给激活切成 `17` 条薄行带（`Th=2, Tw=34`）多出来的输入切缝流量！所以虽然输入 Halo 比例涨到 `39.5%`，但整网总 DRAM 反而从 `3,831 KB` **腰斩到 `2,013 KB`**、总周期直降 30%！
  > 2. **为什么 O3 能瞬间打到 `0.0%`？** 因为 O2 选的是整行切 H（`Tw = 34`），到了 O3 开启 **片上 Halo Line-Buffer Reuse** 时，`c2_out` 的 16 条内部切缝每条 2 行都直接从上一块 Ping/Pong Bank 尾部片上拷贝（`halo_src_sram = prevBank, halo_rows = 2`，`0 DRAM Bytes`），DRAM 只异步预取新增的 `Th = 2` 行！**最终既吃满了 Weight-Stationary 零权重重读，又实现了输入 0% Halo 重读！**
  > 3. **为什么 `VGG-11` O3/O4 还剩 `17.5%`？** 因为 `VGG-11` 只有浅层 `Conv1` 满足整行切 H + WS（已实现 `0%` Halo），以及深层 `Conv7/8`（`14×14`）空间完全不切分（天然 `0%` Halo）；而中间大通道层 **`Conv4~6`（`Ci = 256/512`）** 走 `Stream-Ci` 流式切输入通道，每换一段 `Ci` 都会冲刷片上输入缓冲（同时全通道 2 行 Halo `512 × 2 × 56 × 4B = 224 KB` 物理上根本塞不进 `128 KiB` SRAM），所以必然保留这 `~17.5%` 的切缝重读。
- **面试官追问**：
  1. **追问 1**：你在 `MiniConvNet` 的 O3 里用 Ping Bank 正在计算的同时，把 Ping Bank 末尾的 2 行拷贝给 Pong Bank 顶部——这不会引发数据竞争吗？
     - *破局思路*：不会！在 `CONV2D_TILE` 计算第 `hIdx` 块期间，Ping Bank 处于**纯只读（Read-Only）状态**，不会被任何写指令修改；并发读取它末尾的 2 行拷贝到另一块空闲的 Pong Bank，属于读-读并发（RAR），完全无数据冒险；且只有等 Ping Bank 计算完毕后，下一轮才会覆写它（WAR 门控保护）。
  2. **追问 2**：`VGG-11 Conv3`（`128→256, 56×56`）在 O3 FP32 走 `Stream-Ci`，到了 O4 INT8 怎么自动变成 `WS+DB(7×7)` 了？这是写死规则还是代价模型自己搜出来的？
     - *破局思路*：完全由 `chooseOptimalConv2DTile` 的周期代价模型自动搜出！FP32 下单组权重 `32×128×9×4B = 144 KB > 128 KB` 根本放不下，候选集里只有 `Stream-Ci` 合法；INT8 下权重缩 4×，连 `Tco=64` 的整组权重也仅 `72.0 KB`（加 `C_acc 16 KB + 双缓冲输入 25 KB = 113.3 KB ≤ 128 KB`），代价模型发现 `WS` 消除了权重重读、总周期远低于 `Stream-Ci`，便自动跃迁为 `WS+DB(7×7)`！

---

### Q21. 你在简历里强调 `VGG-11 Features` 有 `35 MB` 权重，但整个 MLIR 文本只有 `6.5 KB`；而且你只跑了 `VGG-11 Features`（8 个 Conv + 5 个 MaxPool）没有接后面的 3 层全连接分类头。请讲讲你们的「外置权重机制」是怎么贯穿编译全链路的，以及为什么不做完整分类头？

- **考察意图**：考察大模型编译器的工程基础设施意识（防 IR 文本膨胀）和抓主要矛盾的项目把控力。
- **参考回答**：
  > 这涉及两个很实际的工程决策：
  > 1. **外置权重机制（`top.weight` / `npu.weight`）**：早期小模型把权重写成十六进制 `arith.constant dense<"0x...">` 内联在 MLIR 文件里，但 `35 MB` 的 FP32 权重变成十六进制文本会膨胀为 **`70 MB`**，每个 Pass（`top-fuse` → `top-to-npu` → `npu-quantize` → `npu-tiling` → `npu-lower-to-cmd`）都要反复 parse 和 print 这 `70 MB` 文本，编译耗时飙到几十秒。所以我对总权重 `> 1 MiB` 的模型在 `onnx_importer.py` 中直接把裸二进制落盘为 `raw_weights.bin`，MLIR 里只保留轻量的 `top.weight {offset, nbytes}`（整张 VGG-11 的 IR 仅 **`6.5 KB`**）；在 `--npu-quantize` 阶段，`quantizeExternalWeight` 直接按偏移流式读取 `raw_weights.bin`、量化并追加写入 `weights_i8.bin`（`35 MB → 8.8 MB`），最后 `mini-npu-codegen` 直接流式拷贝打包进 `weights.bin`，整个编译管道耗时 `< 100 ms`！
  > 2. **为什么聚焦 `VGG-11 Features` 而暂缓 3 层 FC 分类头**：官方 VGG-11 全网 1.33 亿参数里，Features 部分仅占 `35 MB`（7% 权重）却贡献了 **超过 98% 的计算量（`7.5G MACs`）和全部 4D 空间分块 / Overlap / MaxPool 难点**；而第一层分类头 `Linear(25088 → 4096)` 单层权重就高达 **`392 MiB`**，本质只是我们在 `DeepResMLP` / `MiniMobileNet` 上已经验证透彻的 2D MatMul（唯一额外细节是 `NCHW → Flatten` 顺序不能被 `NHWC` 搞反）。把主力精力聚焦在 Features 既验证了 98% 的算力与 `98× SRAM` 极限溢出，又让全套 6 项 CTest 回归在 14 秒内跑完。
- **面试官追问**：
  1. **追问 1**：你刚提到如果后端把 Conv2D 改成 `NHWC` 布局，接 VGG-11 分类头的 `Flatten` 最容易静默算错——具体怎么错？怎么防？
     - *破局思路*：官方 PyTorch 导出的第一层 Linear 权重 `[25088, 4096]` 是按 `NCHW` 展平顺序训练的（先放通道 0 的 49 个空间点，再放通道 1 的 49 个点）；如果设备侧最后一层 Pool 输出是 `NHWC`（先放点 `(0,0)` 的 512 个通道），直接 Reshape 展平维度虽然都是 `[1, 25088]` 不报错，但 logits 会完全错乱！解法有两种：要么在 `Flatten` 前插一个 `Transpose(NHWC → NCHW)`，要么更优雅地在**编译期离线重排首层 Linear 权重行索引**（零运行时开销！）。

---

### Q22. 你的 `VGG-11 Features` 拥有 `7.5G MACs`，你在 Python 仿真器里居然仅用 `287 ms` 就跑完了全精度 INT8 仿真，而且还比对了 ONNX Runtime 1.32.0 CPU（`16.83 ms`）。你怎么做到的？用浮点 BLAS 算 INT8 累加难道没有精度误差吗？另外 `VGG-11` O0→O4 加速比 `6.13×` 为什么远低于 `DeepResMLP` 的 `27.60×`？

- **考察意图**：考察高性能数值计算原理（IEEE-754 精度边界）、Roofline 起点意识以及对仿真器 vs 真实 CPU 对比的清醒认知。
- **参考回答**：
  > 这里包含三个底层硬核点：
  > 1. **`float64` BLAS 实现 100% bit-exact 的 INT8→INT32 累加**：每个 `conv2d_tile` 用 `np.lib.stride_tricks.sliding_window_view` 做零拷贝 Implicit Im2Col，但 NumPy 原生 `int32 @ int32` 不走 BLAS 慢上百倍。利用 IEEE-754 `float64` 拥有 **53-bit 精确整数尾数（无损覆盖 $\pm 9 \times 10^{15}$）** 的特性，远超 32-bit 整数上限（$\pm 2.14 \times 10^9$），先把 `int8` 块转为 `float64` 调底层的 Accelerate/OpenBLAS 矩阵乘，再转回 `int32`——**速度吃满多核 BLAS（7.5G MACs 仅 287 ms），数学上与硬件 `int32` 累加器 0 舍入误差、100% 比特级一致！**
  > 2. **与 ONNX Runtime 1.32.0 CPU 的公平参照**：在 `calibrate.py` 里用 warmup+repeats 实测了纯 ORT CPU 推理耗时（`VGG-11 Features = 16.83 ms`），对比我们 `500 MHz` 端侧虚拟 NPU O4 INT8 预估耗时 `16.075 ms`（几乎追平多核桌面 CPU），明确区分“宿主 Python 仿真速度（287 ms）”与“目标 NPU 物理周期估算（16.075 ms）”。
  > 3. **为什么 VGG-11 加速比是 `6.13×` 而非 `27×`**：因为 VGG-11 的 `3×3` 卷积在 O0 Baseline（`16×16`）下就已经有 9× 感受野权重复用，**初始 MAC 利用率已高达 `59.3%`**（而 2D `16³` 矩阵乘 O0 仅 `8.0%`）。FP32 下把 MAC 利用率从 `59.3%` 榨到接近理论极限的 **`92.5%`**（`1.56×`），再叠加 INT8 `4×` 算力翻倍，物理天花板就在 `1.56 × 4 ≈ 6.24×`，实测 `6.13×` 几乎打满了硬件理论上限！

---

## 模块七：外围闭环仿真验证与架构演进视野（2 题 · 8%）

### Q23. 你简历上写出了非常漂亮的 `27.60× / 26.00× / 7.27× / 6.13×` 加速比和最高 `74.3%` DMA 掩盖率，但这些数字跑在你自己写的 Python 周期级仿真器上。作为面试官，我怎么确信这些性能收益不是“仿真器迎合编译器刷出来的”，而是具备真实工程说服力的？你的仿真模型和真实 NPU 硅片有哪些差距？

- **考察意图**：考察工程严谨度、批判性思维（Critical Thinking），以及是否真正理解硬件微架构细节（忌讳吹嘘“我的仿真器 100% 精准”）。
- **参考回答**：
  > 我主要通过两道防线保证结果可信：
  > 1. **功能正确性独立背书**：仿真器不是只算假周期，而是用零拷贝 NumPy `as_strided` 视图严格按照物理 `dram_offset`、`sram_addr`、2D Stride 和 INT8 整数累加规则真实执行每一条指令，最终输出与独立的 **ONNX Runtime CPU 黄金参考**逐元素比对（FP32 最大误差 `~3e-6`，INT8 余弦相似度 `>0.999`），确保任何地址算错、越界、Scale 错位或同步漏写都会立刻暴露；
  > 2. **防“虚假并行”与自动化回归**：双队列时钟模型显式建模了 `dma_clock`、`compute_clock`、同步阻塞、固定启动开销以及 **`sram_read_done[addr]` WAR 读完成门控**，杜绝“计算还没读完、DMA 就覆盖同一 Bank”的作弊加速；同时通过 CTest 对双网络严格断言 `O0 > O1 > O2 > O3 > O4` 周期单调递减及 `SRAM <= 128 KiB`。
  > 当然，我也很清楚这套**指令级分析仿真模型（Cycle-Approximate）**和真实 RTL 硅片的简化差距：① 未建模 **DRAM Bank 冲突、Row-Buffer 命中率及非连续 2D Strided 访存的带宽衰减**；② 未建模 **片上 SRAM Multi-Bank Conflict** 和 NoC 总线争用；③ 未建模 **脉动阵列填充/排空（Fill/Drain）及非 64 对齐尾块的硬件空转损耗**。因此它的定位是**编译器优化方向验证与 Pass 消融的代理模型**，用于判断相对趋势和瓶颈转移，而非绝对流片周期签核。
- **面试官追问**：
  1. **追问 1**：你刚说非连续的 2D Strided DMA 在真实 DRAM 上会掉带宽，如果真实芯片要求行连续访问才能打满带宽，你的编译器在数据布局（Data Layout）上该怎么优化？
     - *破局思路*：在编译期对静态权重 `B` 做 **Pre-packing / Fractal Layout（如 `NK` 重排为 `(N/64, K/64, 64, 64)` 分形/块状排布，类似昇腾的 `FRACTAL_NZ`）**，让每次搬运一个 `64×64` 权重 Tile 都变成完全连续的一整段 1D 突发读写（Burst），彻底消除 Strided 访存的 DRAM 带宽衰减！

---

### Q24. 【压轴开放题】你现在已经打通了 2D MatMul 和 4D 标准视觉骨干（`VGG-11 Features`），如果让你把这套端侧 NPU 编译器继续推进到工业级前沿模型——比如 **含 `DepthwiseConv` 与跨层片上融合的完整 MobileNet/YOLO** 或者 **端侧大模型 LLM（含动态序列长度、`KV Cache`、FlashAttention）**——你觉得现有三层 IR 和四个 Pass 最大的架构瓶颈在哪？你会怎么演进？

- **考察意图**：考察系统级架构演进能力、技术视野，以及能否将手头项目与工业界真实大问题（CV Layer Group / LLM 编译器）建立映射。
- **参考回答**：
  > 现有架构已经验证了 2D/4D 单算子分块、外置大权重、片上 Halo 行复用与双缓冲，如果继续向工业级 CV 和 LLM 演进，还需要突破三个核心瓶颈：
  > 1. **跨层片上融合（面向 CV 视觉 Layer Group 与 DepthwiseConv）**：虽然 `VGG-11` 单层内实现了 Halo 行复用，但 `Conv1` 的 `12.25 MiB` 输出仍要先写回 DRAM 再被 `Pool1` 读回。下一步需要在 Layer 2 引入 **TPU-MLIR 风格 Layer Group Pass**，用 DP 把相邻 `Conv → Conv → Pool` 圈进同一个 Group，从尾层输出 Tile 逐层反向套用 Overlap 公式推算多层 Halo，让中间特征图常驻片上 SRAM 零 DRAM 往返；同时针对算术强度极低的 **`DepthwiseConv`** 单独设计面向向量单元的流水线，并在中端引入 `NCHW ↔ NHWC / NC1HWC0` 布局选择 Pass；
  > 2. **静态假设打破（面向 LLM 动态 Shape & KV Cache）**：目前 `StaticShapeTensorOf` 和静态展开的 Command IR 强依赖编译期已知维度，但 LLM Decode 阶段每步 `seq_len` 都在增长，且 `M=1` 极端 Memory-Bound。这要求：① IR 放开符号维度（Symbolic Shape，如 `tensor<?x4096xf16>`）；② Command IR 引入带符号参数的硬件循环/地址描述符，或采用 **多档位 Bucketing（Profile-based Static Graphs）** 编译；③ 量化侧升级为 **Per-Channel + W4A16 / W8A8 Per-Group** 反量化融合算子，减少 Decode 阶段权重带宽瓶颈；
  > 3. **片上融合算子（面向 FlashAttention）**：Attention 的 $QK^T \rightarrow \text{Softmax} \rightarrow V$ 如果落回 DRAM 会直接撑爆带宽，需要引入类似 FlashAttention 的 **Online Softmax 分块归约** 支持，把整个 Attention 作为一个片上多阶段循环融合在 SRAM 里完成。
- **面试官追问**：
  1. **追问 1**：你刚提到 LLM Decode 阶段 `M=1` 是极度 Memory-Bound（矩阵乘退化为 GEMV），如果把你现在的编译器直接拿去跑 `M=1` 的 GEMV，你觉得 O1~O4 四个 Pass 里哪几个会直接失效或收益大打折扣？
     - *破局思路*：① `Tiling` 的 `tm` 被迫退化为 `1`，算术强度被硬锁在 $1/e$（FP16 仅 0.5 MAC/Byte，INT8 仅 1 MAC/Byte），怎么搜块都逃不出 Memory-Bound；② `Pin-A` 几乎没有收益（`A` 只有几 KB），真正卡死带宽的是权重 `B`，此时唯一立竿见影的救星是 **更低比特的权重量化（W4A16 / INT4）** 和 **双缓冲异步预取权重（隐藏权重搬运延迟）**，以及把 Batch 拼大（Continuous Batching）来恢复 `M` 维复用。

---

## 面试实战提醒：临场答题的「黄金三步法」

在真正面对 MLIR / AI 编译器面试官时，回答任何一道关于红框内 Pass 的问题，建议严格套用以下结构（控制在 **60~90 秒**，留出空间给面试官顺势追问）：

1. **一句话给结论（定位 IR 层 + 解决什么硬件痛点）**：先明确是在哪一层 IR、针对什么硬件瓶颈（访存带宽、SRAM 容量、位宽溢出还是流水线气泡）；
2. **两三句讲核心机制（MLIR 工程手段 + 关键边界处理）**：点出真实的 MLIR 组件（`GreedyPatternRewriteDriver`、`DialectConversion`、`MemoryEffects`、Cost Model 公式、双缓冲状态机）和避坑细节（`hasOneUse`、`onnx.name` 透传、WAR 冒险等）；
3. **一句话落数据 + 主动亮出局限与演进方向**：顺口带出 `O0 → O4` 里对应的精准数字（如 `8 MACs/Byte` 拐点、`80.25 KB` 回退、`60.8% → 47.8%` 归因），再主动补一句“当前方案在 XX 场景有局限，工业级可以演进为 YY”——这是最容易把面试节奏拉进自己舒适区、拿到 **Strong Hire** 的高级技巧。
