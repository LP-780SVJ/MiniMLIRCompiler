# MiniNPUCompiler 纵横交错深度复习计划（从「怎么做」到「为什么这么做」）

> **配套文档**：[interview_guide.md](interview_guide.md)（面试话术、2D/4D 代码走读与 22 题深挖问答） · [interviewer_mock_qa.md](interviewer_mock_qa.md)（24 题资深面试官高压模拟拷打）  
> **10 张高清教学图集索引**：  
> - 主线与 2D 机理：[01-三层 IR 编译流水线](assets/01-compiler-pipeline.png) · [02-2D SRAM 静态布局](assets/02-sram-layout.png) · [03-双队列软流水时序](assets/03-dual-queue-sequence.png) · [04-四大横切主线](assets/04-crosscutting-themes.png)  
> - 四大基准拓扑图：[05-DeepResMLP](assets/05-deep-res-mlp.png) · [06-MiniMobileNet](assets/06-mini-mobilenet.png) · [07-MiniConvNet](assets/07-mini-convnet.png) · [08-VGG-11 Features](assets/08-vgg11-features.png)  
> - 4D Conv2D 专项：[09-Conv2D Overlap/Halo 数学原理](assets/09-conv2d-overlap-math.png) · [10-Conv2D SRAM 内存布局与策略跃迁](assets/10-conv2d-sram-layout.png)

---

## 复习总纲：为什么需要「由浅入深、纵横交错」？

单纯按文件从头读到尾，容易陷入「**只见代码实现（How），不见设计动机（Why）**」的误区：面试官只要换个角度追问（比如“如果 SRAM 砍半会怎样？”“为什么量化放在 Tiling 之前？”“为什么 `MiniMobileNet` O3 峰值 SRAM 反而比 `DeepResMLP` 小？”），死记代码就会立刻卡壳。

本计划采用 **5 阶段 · 7 模块（约 12~16 小时，可按 7 天每天 2 小时或 3~4 天集中冲刺完成）** 的立体学习法：
- **由浅入深**：`黑盒直觉 → 纵向逐 Pass 追问 Why → 横向四主线贯通 → 动手反证实验 → 白板复述与批判演进`；
- **纵横交错**：纵向按编译流水线逐层下钻，横向用 **内存/精度/性能/MLIR 机制** 四条主线把分散在不同文件里的设计决策缝合成一张知识网。

| 阶段 | 模块 | 核心目标（从 How → Why） | 建议耗时 | 交付自测物 |
| --- | --- | --- | :---: | --- |
| **Phase 1 · 宏观入局** | **M1**：四网端到端黑盒与 IR 演变全景 | 建立 2D+4D 全链路画面感，看懂 6 份中间 MLIR 与 VGG-11 `6.5 KB` 外置权重 IR | 1.5 h | 不看文档画出三层 IR 与四网互补定位 |
| **Phase 2 · 纵向深挖** | **M2**：前端导入 + Top 图层融合 + Dialect Conversion | 理解「为什么先图优化再转硬件 IR」、外置权重机制与 6 条融合规则汇流性 | 2.0 h | 讲清 6 条融合优先级、`hasOneUse()` 与 `onnx.name` 传递 |
| **Phase 2 · 纵向深挖** | **M3**：对称 INT8 PTQ 量化、外置权重量化与校准闭环 | 理解「为什么量化必须在 Tiling 之前」、`35M→8.8M` 流式量化与 `MaxPool` Scale 透传 | 2.0 h | 徒手推导出 MatMul/Conv/Add 量化还原公式 |
| **Phase 2 · 纵向深挖** | **M4**：2D MatMul & 4D Conv2D Tiling、Overlap 推导与 Halo 复用 | 吃透 Roofline、切 H/切 W Overlap 公式、H+W 四角冗余、WS vs Stream-Ci 与 O3 Halo 行复用 | 3.0 h | 白板推导 Overlap 公式 + 写出双缓冲/Halo 复用伪代码 |
| **Phase 2 · 纵向深挖** | **M5**：CodeGen 与双队列周期级仿真器（含 Implicit Im2Col） | 理解双队列时钟、WAR 门控、`float64` BLAS 精确 INT8 原理与 ORT CPU 耗时对齐 | 2.0 h | 手算 `64³` Tile 周期并解释 `float64` 53-bit 无损累加 |
| **Phase 3 · 横向贯通** | **M6**：四大横切架构主线 + 7 个动手反证实验 | 打破文件边界，用「破坏与拆包观察」验证 2D/4D 关键设计的不可替代性 | 2.5 h | 完成 7 个反证实验记录与四模型数据互证 |
| **Phase 4 · 输出通关** | **M7**：架构批判、演进路线与高压面试模拟 | 主动指出系统局限并给出 P0~P2 工业级演进，完成 22+24 题闭卷过关 | 2.0 h | 录音完成 3 分钟陈述 + 白板 5 图 + 闭卷抽答 |

---

## Phase 1 · 宏观入局（先见森林，再见树木）

### 模块 M1：黑盒运行与 6 份中间产物对照（1.5 h）

**核心目标**：先别急着读 C++ 细节，通过**亲手跑一次双模型 Benchmark + 逐份对比中间 IR**，建立「输入进去什么、每一关变了什么、输出出来什么」的肌肉记忆。

#### 1. 动手实操
在项目根目录一键运行四大模型（`DeepResMLP` / `MiniMobileNet` / `MiniConvNet` / `VGG-11 Features`）全量对比（自动包含 ONNX Runtime 1.32.0 CPU 计时比对）：
```bash
.venv/bin/python code/MiniMLIRCompiler/python/e2e/benchmark.py --model all --out-dir code/MiniMLIRCompiler/build/benchmark
```

#### 2. 按顺序打开 `MiniMobileNet`（2D）与 `MiniConvNet` / `VGG-11`（4D）的中间产物对照观察
1. `build/benchmark/vgg11_features/01-top.mlir` — 观察官方 VGG-11 21 个 ONNX 节点如何通过 `top.weight {offset, nbytes}` 外置权重把整份 IR 压缩到仅 **`6.5 KB`**
2. `build/benchmark/mini_convnet/O1/02-fused.mlir` — `Conv+ReLU`、`Add+ReLU` 融合后从 13 节点缩减为 8 个计算 Op
3. `build/benchmark/mini_convnet/O2/03-npu.mlir` — Dialect Conversion 后彻底消灭 `top.*`，统一收敛到 `npu.*`
4. `build/benchmark/vgg11_features/O4/03b-quantized.mlir` — 权重流式量化至 `weights_i8.bin`（`35 MB → 8.8 MB`），`npu.maxpool2d` 直接透传 Scale
5. `build/benchmark/mini_convnet/O2/04-tiled.mlir` vs `O4/04-tiled.mlir` — 对比 `c2_out` 从 FP32 `tile_h=2` 跃升至 INT8 `tile_h=7`（`3.5×`）、`VGG-11 Conv3` 从 `stream_ci` 解锁 `ws`！
6. `build/benchmark/mini_convnet/O3/05-cmd.mlir` — 亲眼找到 `npu.dma_load_3d` 中的 `halo_src_sram` 与 `halo_rows = 2`（O3 片上 Halo 行复用！）
7. `build/benchmark/vgg11_features/O4/package/program.json` — 最终交给仿真器执行的 Flat 指令流与张量地址表

#### 3. 本模块必须想透的「Why」问题
- **Why 1**：为什么不从 ONNX 直接用 Python 吐出 `program.json`，而要绕一圈做 **3 层 MLIR Dialect**？
  > 思考提示：对比 [TopOps.td](../include/Top/TopOps.td) 与 [NPUOps.td](../include/NPU/NPUOps.td)——关注关注点分离（SoC）、每层独立 Verifier、Pass 独立开关消融与复用 MLIR 基础设施。
- **Why 2**：为什么需要 **4 个互补基准网络**（`DeepResMLP` / `MiniMobileNet` / `MiniConvNet` / `VGG-11 Features`）？
  > `DeepResMLP` 测 2D 小批量计算密集；`MiniMobileNet` 测 2D `16× SRAM` 全三维溢出；`MiniConvNet` 用非 2 的幂次 `68×68` 一次性覆盖 `Overlap = 3/2/1/0` + 奇数尾块 + 4D 残差；`VGG-11 Features` 用官方 `7.5G MACs` 主干压测 **`98× SRAM` 极端溢出 + `35 MB` 外置大权重**！

---

## Phase 2 · 纵向深挖（按 Pass 流水线追问每一个设计决策）

### 模块 M2：前端导入、图级融合与 Dialect Conversion（2.0 h）

**必读源码**：
- [generate_network.py](../python/frontend/generate_network.py) → [onnx_importer.py](../python/frontend/onnx_importer.py)
- [TopOps.td](../include/Top/TopOps.td) & [TopOps.cpp](../lib/Dialect/Top/TopOps.cpp)
- [TopFusion.cpp](../lib/Transforms/TopFusion.cpp)
- [TopToNPU.cpp](../lib/Conversion/TopToNPU.cpp)
- 单测：[fusion.mlir](../test/ir/fusion.mlir)、[invalid_shape.mlir](../test/ir/invalid_shape.mlir)、[test_passes.py#L21-L46](../test/ir/test_passes.py#L21-L46)

**带着 4 个「Why」逐行读代码**：
1. **为什么 `onnx_importer.py` 用十六进制 `dense<"0x...">` 编码权重（[onnx_importer.py#L15-L17](../python/frontend/onnx_importer.py#L15-L17)）？**
   - 避免十进制浮点文本序列化带来的精度截断误差，保证位级（bit-exact）FP32 权重导入！
2. **为什么 [TopFusion.cpp](../lib/Transforms/TopFusion.cpp) 里除了 `FuseMatMulBiasRelu(benefit=4)` 和 `FuseMatMulBias(benefit=3)`，还要多写一条 `FuseFusedMatMulRelu(benefit=2)`（[TopFusion.cpp#L71-L89](../lib/Transforms/TopFusion.cpp#L71-L89)）？**
   - 理解 `GreedyPatternRewriteDriver` 的工作队列遍历顺序与重写系统**汇流性（Confluence）**：无论先扫到 `Add` 还是 `ReLU`，最终都能收敛到同一个最优融合态。
3. **为什么 `hasOneUse()` 只检查中间被吸收的 `mm`/`add`（[TopFusion.cpp#L31-L35](../lib/Transforms/TopFusion.cpp#L31-L35)），而不检查末端 `relu`？**
   - 对照 `MiniMobileNet` 的 `b2_out`（被 `b3_exp` 和 `b3_res` 共用）与 [fusion.mlir#L9-L11](../test/ir/fusion.mlir#L9-L11) 的 `mm2`（被 `relu2` 和 `return` 共用），彻底搞懂 SSA Use-Def 链上的融合安全边界！
4. **为什么融合要放在硬件无关的 `Top` 层，而不是放进 `NPU` 层？以及为什么 [TopToNPU.cpp#L110-L119](../lib/Conversion/TopToNPU.cpp#L110-L119) 用 `applyFullConversion` 而不是 `applyPartialConversion`？**
   - `applyFullConversion` 配合 `target.addIllegalDialect<top::TopDialect>()` 是强契约保障：保证不会漏掉任何未降级的 `top.*` Op 悄悄流进后端。

---

### 模块 M3：对称 INT8 PTQ 量化与离线校准（2.0 h）

**必读源码**：
- [calibrate.py](../python/frontend/calibrate.py)
- [NPUQuantize.cpp](../lib/Backend/NPUQuantize.cpp)
- 仿真侧量化实现：[simulator.py#L128-L147](../python/sim/simulator.py#L128-L147)、[simulator.py#L174-L208](../python/sim/simulator.py#L174-L208)

**带着 5 个「Why」逐行读代码**：
1. **为什么 `--npu-quantize` 必须排在 `--npu-tiling` 之前（而不是先 Tiling 再量化）？**
   - **这是最经典的 Pass Ordering 面试题！** 量化把元素位宽从 `4B` 降为 `1B`，彻底改变了 `A/B` 切片的 SRAM 体积！如果先做 Tiling/Pin-A 决策，编译器会按 FP32 的 `16 KB/切片` 规划，直接错失 `MiniMobileNet` 中 `b2_out` / `b3_proj_out` 在 INT8 下解锁 `Pin-A` 驻留的巨大红利！
2. **为什么选对称量化（`zero_point = 0`），并且权重静态量化、Bias 保持 FP32？**
   - 推演非对称量化的 3 个交叉补偿项，对比对称量化的硬件极简性；理解 Bias 体积小（仅 `N × 4B`）但对均值偏移高度敏感，留在 Epilogue 浮点域加是工业界标配（TPU-MLIR / TensorRT / ONNX Runtime 均如此）。
3. **为什么 `npu.matmul` 的 `C` 累加器在 INT8 下仍用 `INT32`（4 字节），而 `npu.relu` 量化后 `qScale` 直接透传不变（[NPUQuantize.cpp#L210-L223](../lib/Backend/NPUQuantize.cpp#L210-L223)）？**
   - 算一遍 `127 × 127 × K` 的溢出临界点（`K >= 3` 即爆 `INT16`）；证明对称量化下 `ReLU` 满足单调保序且零点不变。
4. **为什么 2D 残差 `Add`（如 `b1_out` / `b3_out`）不能直接把两个 `int8` 相加？代码是怎么处理的？**
   - 追踪 [NPUQuantize.cpp#L184-L209](../lib/Backend/NPUQuantize.cpp#L184-L209) 如何给 2D 残差分支绑定 `sLhs`/`sRhs`/`sOut`，再看 [simulator.py#L174-L184](../python/sim/simulator.py#L174-L184) 的反量化相加再重定量化。
5. **为什么 [NPUQuantize.cpp#L244-L247](../lib/Backend/NPUQuantize.cpp#L244-L247) 要用 `rbegin()` 逆序擦除旧 FP32 Op？**
   - 沿着拓扑序，后生成的 Op 引用前生成的 Op；逆序删除保证先删消费者、再删生产者，满足 MLIR `use_empty()` 断言。

---

### 模块 M4：2D MatMul & 4D Conv2D Tiling、Overlap 原理与双缓冲异步 DMA（3.0 h）

**必读源码与教学图**：
- 图解：[02-2D SRAM 布局](assets/02-sram-layout.png) · [09-Conv2D Overlap/Halo 数学原理](assets/09-conv2d-overlap-math.png) · [10-Conv2D SRAM 布局与策略跃迁](assets/10-conv2d-sram-layout.png)
- 源码：[HardwareConfig.h](../include/NPU/HardwareConfig.h) · [NPUTiling.cpp](../lib/Backend/NPUTiling.cpp) · [NPULowerToCmd.cpp](../lib/Backend/NPULowerToCmd.cpp)

**带着 9 个「Why」逐行读代码（2D × 6 + 4D × 3）**：
1. **为什么 [NPUTiling.cpp](../lib/Backend/NPUTiling.cpp) 在 O2 就提前按双缓冲预算校验 SRAM？**
   - 防止 Tiling 选出「单缓冲勉强塞下、但 O3 开双缓冲塞不下」的尺寸，体现中端 Pass 对后端调度约束的前瞻性（Pass 协同设计）。
2. **为什么 2D 打分函数用算术强度 $\text{AI} = \frac{T_m T_n T_k}{(T_m T_k + T_k T_n)e}$ 作为第一优先级？**
   - 结合 Roofline 模型手算 `virtual-npu-v1` 的拐点：FP32 `8 MACs/Byte`、INT8 `32 MACs/Byte`，再算 `16³`（`2 MACs/Byte`）vs `64³`（`8 MACs/Byte`）带来的 **4× 访存效率 + 64× 启动开销摊薄**！
3. **为什么把 `pinA` 的最终拍板放在 Pass 4，而不是在 Pass 3 写死？**
   - `pinA` 能否放下依赖 `doubleBuffer` 是否开启；Pass 3 表达优化意图，Pass 4 结合实际双缓冲开关与精确 SRAM 预算做可行性裁决与安全回退。
4. **为什么循环序选 `M → N → K`（Output-Stationary for C），而不是 `K` 在最外层？**
   - `C` 是 4 字节累加器且末尾绑定 Epilogue；K 在最内层保证 `C` 只写回 DRAM 一次且 Epilogue 无需落盘中间值。
5. **背会并能在白板上 2 分钟写出双缓冲异步 DMA 状态机**：
   - 重点理解：`issuePrefetch(0)` Prologue → 循环内先 `WAIT(currEvs)` → 紧接着立刻 `issuePrefetch(k+1)` → 再执行 `MATMUL_TILE(k)`！写反顺序会导致 Overlap 归零。
6. **为什么每个 Op 的 SRAM 都从 `0` 开始分配，而 DRAM 是线性累加？**
   - 算子间串行使片上 SRAM 天然 100% 复用；DRAM 侧未做跨 Op Liveness 回收，可作为面试 P1 优化点主动提出。
7. **【4D 核心】对着 [09-conv2d-overlap-math.png](assets/09-conv2d-overlap-math.png) 徒手推导出输出窗口反推输入坐标、硬件补零与相邻切缝 Overlap 公式**：
   - 验证 `h_raw0 = h0*sh - ph`、`h_raw1 = (h1-1)*sh + Kh - ph`、`overlap_h = max(0, Kh - sh)`，并算出切 $N_h \times N_w$ 块时的**四角二次冗余项 $(N_h-1)(N_w-1)\cdot\text{ovl}_h\cdot\text{ovl}_w$**，彻底明白为何优先**整行切 H（`Tw = Wo`）**！
8. **【4D 核心】对照 [10-conv2d-sram-layout.png](assets/10-conv2d-sram-layout.png)，算清 3 个真实层的 SRAM 字节账**：
   - 场景 1：`VGG-11 Conv1`（`98× SRAM`）为何 `(1, 224, 64, 3)` 仅占 `78.8 KB` 就能做 `WS + HaloReuse`；
   - 场景 2：`MiniConvNet c2_out` 为何 O2 Halo 飙升到 `39.5%`、O3 归零至 `0.0%`、O4 INT8 `Th` 从 `2` 暴增到 `7`；
   - 场景 3：`VGG-11 Conv3` 为何 O3 走 `Stream-Ci`，O4 INT8 自动解锁 `WS+DB(7×7)`！
9. **【4D 核心】理解 O3 片上 Halo Line-Buffer Reuse 的无竞争并发原理**：
   - Ping Bank 在 `CONV2D_TILE` 期间是只读的，并发拷贝其末尾 `overlap_h` 行至 Pong Bank 顶部（`0 DRAM Bytes`）完全无数据冒险；DRAM 仅异步预取增量新行写入 `dst_h_offset = overlap_h`。

---

### 模块 M5：CodeGen 打包与双队列周期级仿真器（2.0 h）

**必读源码**：
- [mini-npu-codegen.cpp](../tools/mini-npu-codegen/mini-npu-codegen.cpp)
- [simulator.py](../python/sim/simulator.py)
- [benchmark.py](../python/e2e/benchmark.py)

**带着 4 个「Why」逐行读代码**：
1. **为什么拆成 `program.json`（元数据+指令流）和 `weights.bin`（扁平二进制权重）两个文件，而不是全塞进 JSON？**
   - JSON 存百万级浮点权重体积膨胀 3~5 倍且解析极慢；分离后贴近真实 NPU 固件 ABI（指令段 + 只读权重段，`np.frombuffer` 零拷贝加载，[simulator.py#L51-L53](../python/sim/simulator.py#L51-L53)）。
2. **为什么 [simulator.py#L11-L25](../python/sim/simulator.py#L11-L25) 要用 `as_strided` 模拟 2D Strided DMA，而不是直接做 Python 切片？**
   - 端侧 NPU DRAM 是一维字节数组，切片 `[m0:m0+tm, k0:k0+tk]` 在物理内存上是非连续的，必须靠硬件 2D DMA 的 `dram_offset + src_stride_bytes` 搬运到 SRAM 紧凑缓冲；用 `as_strided` 既能 100% 验证编译器生成的每一个字节偏移和步长没错（算错 1 字节精度立刻炸），又避免了 Python 双层循环带来的百倍慢速。
3. **深入理解双队列同步与 WAR 冒险保护（[simulator.py#L62-L124](../python/sim/simulator.py#L62-L124), [#L163-L166](../python/sim/simulator.py#L163-L166)）**：
   - 画一遍 `k=0, 1, 2` 时 `dma_clock`、`compute_clock`、`event_ready[ev]`、`sram_read_done[addr]` 四个变量每一步的数值变化！
   - 理解为什么 `DMA_STORE` 写 `start = max(dma_clock, compute_clock); dma_clock = compute_clock = start + cyc`（双队列同步屏障）。
4. **手算验证**：拿 [virtual-npu-v1.json](../configs/virtual-npu-v1.json) 参数，亲手算一遍单个 `64×64×64` Tile 在 FP32（O3）和 INT8（O4）下的 `cyc_dma` 和 `cyc_mm`，印证为什么 O3 Overlap（`48%~61%`）高于 O4（`37%~48%`）！

---

## Phase 3 · 横向贯通与反证实验（打破文件边界，把知识焊死）

### 模块 M6：四大横切架构主线 + 7 个「破坏与拆包观察」微实验（2.5 h）

#### 四大横切主线（横向串联所有文件）

![MiniNPUCompiler 四大横切架构主线](assets/04-crosscutting-themes.png)

> 横切主线图：[04-crosscutting-themes.png](assets/04-crosscutting-themes.png) · 矢量原图：[04-crosscutting-themes.svg](assets/04-crosscutting-themes.svg)

#### 7 个动手反证与拆包实验（每个 5~10 分钟，做完立刻还原代码）

> **方法论**：只看正常跑通的日志，你只能知道「它工作了」；亲手破坏一个前提、看它怎么崩或怎么退化，你才能真正拥有「**为什么必须这么设计**」的直觉！

1. **实验 1（验证 SRAM 感知自适应降级）**：
   - 临时复制一份 `virtual-npu-v1.json` 到 `/tmp/sram32k.json`，把 `sram_bytes` 改成 `32768`（`32 KiB`，仅原来的 1/4），运行：
     ```bash
     .venv/bin/python code/MiniMLIRCompiler/python/e2e/benchmark.py --model mini_mobilenet --config /tmp/sram32k.json --out-dir /tmp/bench_32k
     ```
   - **观察**：`NPUTiling` 自动把 Tile 从 `64³` 降级为 `32³`（或更小），`sram_peak_bytes` 依然严格 `≤ 32 KiB`，且数值精度依然 `3e-6`！
   - **面试收获**：你能自信说出「我的编译器不是把 `64³` 写死在代码里的，而是真正由 `HardwareConfig` 驱动搜索，换一块 `32 KiB` SRAM 的芯片无需改一行 C++ 代码就能自动重新分块！」

2. **实验 2（验证 `MiniMobileNet` 更大空间分辨率的扩展性）**：
   - 运行 `--spatial 2048`（峰值激活 **`4.0 MiB = 32× SRAM`**）：
     ```bash
     .venv/bin/python code/MiniMLIRCompiler/python/e2e/benchmark.py --model mini_mobilenet --spatial 2048 --out-dir /tmp/bench_2048
     ```
   - **观察**：输入规模翻倍到 `32× SRAM` 后，`sram_peak_bytes` 依然纹丝不动停在 `80.2 KB`（O3）/ `56.2 KB`（O4），周期与 DRAM 流量近似线性翻倍。

3. **实验 3（亲眼数 `05-cmd.mlir` 里的 DMA 次数，实证 `Pin-A` 解锁）**：
   - 对比 `MiniMobileNet` 的 `O2/05-cmd.mlir`、`O3/05-cmd.mlir`、`O4/05-cmd.mlir` 中的指令统计：
     ```bash
     for lvl in O0 O1 O2 O3 O4; do
       echo "=== $lvl ==="
       grep -oE '"npu\.(dma_load|dma_store|matmul_tile|vec_op|wait)"' code/MiniMLIRCompiler/build/benchmark/mini_mobilenet/$lvl/05-cmd.mlir | sort | uniq -c
     done
     ```
   - **观察**：
     - `O0 → O1`：`npu.vec_op` 断崖式减少（融合把 Bias/ReLU 全部吞进 `matmul_tile`）；
     - `O1 → O2`：`npu.matmul_tile` 从 `67,584` 暴跌至 `1,056`（精确 **64×**），`npu.dma_load` 降幅甚至大于 64×（叠加了 `Pin-A` 复用）；
     - `O2 → O3`：新增 `npu.wait` 指令数，同时 `dma_load` 数量不变；
     - `O3 → O4`：`dma_load` 数量**进一步下降**！为什么？因为 `b2_out` 和 `b3_proj_out` 在 INT8 下解锁了 `Pin-A(2x)`，直接砍掉了一半的 A 加载指令！

4. **实验 4（反证 `preserveOnnxName` 对量化精度的致命影响）**：
   - 思考（或临时注释 [TopFusion.cpp#L40](../lib/Transforms/TopFusion.cpp#L40) 后重编观察）：如果融合后不把 `relu` 的 `onnx.name` 复制到 `fused_matmul`，`NPUQuantizePass::lookupScale` 会命中回退值 `1.0f / 127.0f`（[NPUQuantize.cpp#L124](../lib/Backend/NPUQuantize.cpp#L124)），INT8 激活立刻严重饱和截断，`cosine_sim` 会暴跌！

5. **实验 5（反证 WAR 冒险门控 `sram_read_done` 的必要性）**：
   - 阅读 [simulator.py](../python/sim/simulator.py)：思考如果把 `start = max(dma_clock, hazard_ready)` 改成 `start = dma_clock`，在计算慢于 DMA（Compute-Bound）的场景下，`dma_clock` 会一路狂奔把 `k=2, 3, 4...` 全部提前塞进 `Bank 0/1`，覆盖掉正在被计算读取的 `k=0, 1` 数据——算出虚假的 99% Overlap，实际上硬件早已数据错乱！

6. **实验 6（亲眼检查 `MiniConvNet` O2 vs O3 的 `05-cmd.mlir`，实证片上 Halo 行复用归零！）**：
   - 运行命令对比 O2 和 O3 的 `halo_rows` 与 `dma_load_3d` 搬运增量：
     ```bash
     grep -E "halo_rows = [1-9]" code/MiniMLIRCompiler/build/benchmark/mini_convnet/O3/05-cmd.mlir | head -n 10
     ```
   - **观察**：在 `O2/05-cmd.mlir` 中所有 `halo_rows = 0`（整网 Halo 冗余高达 `39.5%`）；在 `O3/05-cmd.mlir` 中可以看到清晰的 `halo_rows = 3`（`stem` 5×5/s2）、`halo_rows = 2`（`conv2` / `res_3x3` 3×3/s1）配合 `dst_h_offset`，直接把整网 Halo 冗余打成 **`0.0%`**！

7. **实验 7（亲眼验证 `VGG-11 Features` 外置权重 IR 体积与量化压缩）**：
   - 查看 `VGG-11` 各阶段文件体积：
     ```bash
     ls -lh code/MiniMLIRCompiler/build/benchmark/vgg11_features/01-top.mlir \
            code/MiniMLIRCompiler/build/benchmark/vgg11_features/raw_weights.bin \
            code/MiniMLIRCompiler/build/benchmark/vgg11_features/O4/weights_i8.bin
     ```
   - **观察**：`35 MB` 原始权重通过 `top.weight` 外置后，`01-top.mlir` 仅 **`6.5 KB`**；经过 `--npu-quantize` 流式量化后生成 **`8.8 MB`** 的 `weights_i8.bin`，实现 4× 存储压缩与毫秒级 IR 解析！

---

## Phase 4 · 输出通关与高压面试模拟

### 模块 M7：架构批判、白板复述与闭卷通关（2.0 h）

真正的高手在面试里不是背答案，而是能做到 **3 件事**：**合上笔记能画图、脱口而出算数据、主动指出短板并给出清晰演进路径**。

#### 1. 终极费曼自测检查表（逐项闭卷打勾，全部通过即可上场！）

- [ ] **1 分钟 / 3 分钟项目介绍**：能流畅讲清「三层 IR 分层动机 + 4 个 Pass 解决的瓶颈 + 2D 双网（`DeepResMLP` / `MiniMobileNet`）与 4D 视觉双网（`MiniConvNet` / 官方 `VGG-11 Features`）的互补验证 + ONNX Runtime 1.32.0 精度与耗时对齐」。
- [ ] **白板手绘 5 张核心图**：
  - [ ] 不看 [01-compiler-pipeline.png](assets/01-compiler-pipeline.png)，画出三层 IR 与 4 个 Pass 顺序（标出为什么 `Quantize` 必须在 `Tiling` 之前）；
  - [ ] 不看 [02-sram-layout.png](assets/02-sram-layout.png)，画出 2D `128 KiB SRAM` 分布并解释 `MiniMobileNet` O3 `80.2 KB` vs `DeepResMLP` O3 `112.2 KB`；
  - [ ] 不看 [03-dual-queue-sequence.png](assets/03-dual-queue-sequence.png)，画出 `k=0, 1, 2` 双队列时序图，标出 RAW `WAIT(ev)` 与 WAR `sram_read_done`；
  - [ ] 不看 [09-conv2d-overlap-math.png](assets/09-conv2d-overlap-math.png)，画出 Conv2D 输出反推输入窗口、切 H+W 四角 `4×` 冗余、以及 O3 Ping/Pong 片上拷贝 2 行 Halo 的示意图；
  - [ ] 不看 [10-conv2d-sram-layout.png](assets/10-conv2d-sram-layout.png)，画出 `VGG-11 Conv1`、`MiniConvNet c2_out`（O3→O4 `Th` 扩大 3.5×）与 `VGG-11 Conv3`（O3 `Stream-Ci` → O4 INT8 解锁 `WS`）的 128 KiB SRAM 分配对比。
- [ ] **白板手写核心公式与伪代码**：
  - [ ] `TopFusion` 中 `FuseMatMulBiasRelu` / `FuseConvRelu` 的匹配条件（`hasOneUse()` + `is1DBias` + `preserveOnnxName`）；
  - [ ] Conv2D 精确裁剪与 Overlap 公式（`h_raw0 / h_raw1 / h_in0 / h_in1 / pad_t / pad_b / overlap_h = max(0, Kh_eff - sh)`）；
  - [ ] 双缓冲与 O3 Halo 行复用的 Prologue / Main Loop / Epilogue 伪代码（绝不写反 `issuePrefetch` 和计算顺序！）。
- [ ] **反直觉数据反推零卡壳**：
  - [ ] 能口算出 `16 GB/s @ 500 MHz = 32 B/cyc`、FP32 Roofline 拐点 `8 MACs/Byte`、INT8 拐点 `32 MACs/Byte`；
  - [ ] 能解释 O3→O4 切到 INT8 后 Overlap 比例略降的原因；
  - [ ] 能解释 `MiniConvNet` Halo 为何呈 `15.6% → O2 39.5% → O3 0.0%` 过山车，以及 `VGG-11` O3/O4 为何保留 `17.5%`、总加速比为何是 `6.13×` 而非 `27×`；
  - [ ] 能解释 `float64` 53-bit 尾数为何能让 INT8 卷积 BLAS 仿真 100% bit-exact。
- [ ] **架构批判与 P0~P2 演进路线（拉开与其他候选人差距！）**：
  - [ ] 主动指出当前 4 个演进空间：跨层片上融合（TPU-MLIR Layer Group + 多层 Halo 累加）、DRAM Liveness 静态复用、Per-Channel/W4A16 量化与 2D `Weight-Stationary` / 双 C 异步写回、符号动态 Shape 与 LLM FlashAttention；
  - [ ] 对照 [interview_guide.md](interview_guide.md) 22 题与 [interviewer_mock_qa.md](interviewer_mock_qa.md) 24 题，遮住答案逐题闭卷口述！

#### 2. 推荐面试模拟方式
完成 M1~M6 后，可以按以下顺序做 3 轮模拟问答：
1. **第一轮（架构与 Pass 顺向追问）**：挑一个 2D 层（`MiniMobileNet b2_out`）和一个 4D 层（`VGG-11 Conv1` 或 `Conv3`），追踪它从 ONNX 到仿真器输出周期的完整一生；
2. **第二轮（压力追问与边界场景）**：针对「Conv2D 切 H/W Overlap 推导」「`MiniConvNet 39.5%→0.0%` 反直觉指标」「外置权重 `6.5 KB`」「WAR/RAW 冒险」做连续 5 层追问；
3. **第三轮（开放设计题）**：如果让你在现有 `Conv2D + Halo Reuse` 基础上升级为 TPU-MLIR 的 **多层 Layer Group**，或扩展支持端侧 LLM 动态 Shape 与 KV Cache，你会怎么改这三层 IR 和 Pass 管道？
