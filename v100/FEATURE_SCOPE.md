# V100 detailed feature scope

更新：2026-12-05。此清单细化 [FEATURES.md](FEATURES.md) 的13个实施任务，完整记录开发前确定的八大功能模块。它不增加新的一级任务，I01 foundation 和 I02 A16 Linear/MLP 已完成，19项剩余任务及依赖仍由 [ROADMAP.md](ROADMAP.md) 管理。F-ID 为稳定能力编号，关联 I/R 任务。具体已验证范围见 FEATURES、I01实施记录及 benchmarks；完整推理尚未支持，独立 probe 不能当成生产验收。

范围定义：**核心**＝目标版本应完成并验收的能力；**扩展**＝基础版本之后计划开发的模型或功能；**候选**＝需要正确性及性能实测决定是否采用的实现策略，不承诺全部采用。P0/P1/P2 与 ROADMAP 的实施先后保持一致。子能力的详细进度随所属任务更新；实现中如有范围变化须记录理由、影响和验收证据。

## F01 — 平台与硬件兼容

| ID | 功能 | 任务 | 范围 | 完成条件 |
|---|---|---|---|---|
| F01.01 | POWER9 ppc64le、CUDA12.4、C++20/GCC12、fmt | I01 | 核心 | 原生干净构建、格式兼容和缓存键回归 |
| F01.02 | SM70 源文件/目标隔离、GPU capability、backend dispatch | I01 | 核心 | 架构检测、链接及错误路径；不执行现代 PTX/trap |
| F01.03 | CUDA VMM、Heap 与 GPU device/stream ownership | I01,I07 | 核心 | 真实分配、增长、映射、释放、失败恢复 |
| F01.04 | CPU DRAM/NUMA 感知预算 | R07,I01,I08 | 核心 | 排除 HBM NUMA、预算及 pinned memory 正确 |
| F01.05 | 保留 Ampere/Ada/Blackwell 原后端 | I01,I13 | 核心 | 同一源码、按对应工具链构建并回归；不要求 CUDA12.4 编译 Blackwell |
| F01.06 | 原 CLI/API 兼容、配置与不支持能力的明确诊断 | I01,I05,I06,I13 | 核心 | 保留接口语义，覆盖默认配置与无效参数 |

## F02 — 量化与 Tensor Core 计算

| ID | 功能 | 任务 | 范围 | 完成条件 |
|---|---|---|---|---|
| F02.01 | W16A16（FP16/BF16 存储、FP16 执行） | I02 | 核心 | dtype/转换/范围、真实 GEMM 数值 |
| F02.02 | W8A16、普通 INT8 与 H256 ConvRot | I02,R12V | 核心 | 正确 Scale/旋转域；真实 Ref2VA 矩阵对照 |
| F02.03 | W4A16（INT4）、NVFP4、FP8 软件解码 | I03,R10V,R12V | 核心 | 保留原量化格式、码值/scale/布局，不假设原生低比特 TC |
| F02.04 | Smooth Scale、Hadamard、SVDQuant 与 LoRA | I02,I03,I05 | 核心 | 低秩分支、bias、输入域及恢复顺序正确 |
| F02.05 | 动态 activation 缩放、FP32 accumulation/output/epilogue | I02,I03 | 核心 | 大范围输入、危险投影、下溢/溢出及非有限值测试 |
| F02.06 | FP32 residual、SwiGLU、Gate | I02,I04,I05 | 核心 | 保留宽动态范围及原 Block 数学 |
| F02.07 | 分块解量化与 FP16 workspace 复用 | I02,I03,I08 | 核心 | 压缩权重常态存储，限制临时显存，不重复无谓解码 |
| F02.08 | fused dequant GEMM、register decode、Wide-T MMA、TurboMind/CUTLASS 专用内核 | R10V,I11 | 候选 | 以实际 H3 大矩阵验证优于基础 cuBLAS 路径且许可/依赖可控 |

I02 已实现并验收 A16 Linear/MLP（F02.01/.02、F02.04/.05/.06/.07 的 I02 范围），真实 Ref2VA 主 DiT 200 个 INT8 投影全部通过抽样对照，8 个生产 shape 所选 Lt 算法带 HMMA 标志；[最终验收](features/I02.6-real-ref2va.md)。I03 已实现低比特A16及Smooth/SVD，并验收原始Qwen packed INT4 350个投影；实际native SVDQuant/NVFP4/FP8权重缺失的真实验收仍阻塞（[I03.6](features/I03.6-real-qwen-int4.md)）。I04已完成FP32 NN计算链真实权重验收；完整Block、跨步缓存/预取仍由I05/I08/I11实现。融合内核不得以小批 LLM decode 性能替代 H3 大矩阵实测。

## F03 — Volta Attention

| ID | 功能 | 任务 | 范围 | 完成条件 |
|---|---|---|---|---|
| F03.01 | memory-efficient FP16 Flash/Dense Attention，D128 | R11V,I04 | 核心 | 真实长序列、非整 tile、独立 Q/KV 长度、FP32 softmax stats |
| F03.02 | D64/D72、GQA、causal/full/segment/indexed Mask | I04,I06 | 核心 | VAE/DWD/Qwen 全部实际语义；D72 若 pad 须保留原 scale |
| F03.03 | QK RMSNorm、RoPE、KV cache/prefix/varlen | I04,I06 | 核心 | 位置、stride、全局有效长度、缓存与数值回归 |
| F03.04 | FP32 LSE、Ring block merge | R11V,I04,I10 | 核心/候选 | LSE 输出正确；Ring 是候选模式，空块和全 mask 定义明确 |
| F03.05 | Tela Spark sparse Attention | R16,I11 | 扩展 | 保留原 planner、保护区、选块与 cache 语义；质量/速度对照 |
| F03.06 | Head pipeline，Attention 与通信重叠 | I10,I11 | 候选 | 等价输出、实际跨卡重叠及整体收益 |

I04 的 F03.01–.04 计算层范围已验收：[I04.6](features/I04.6-real-ref2va.md)。包括native密集attention、D64/72/128、GQA、有效长度/因果/区间/prefix mask、QK/RoPE及FP32 LSE；真实Qwen/VAE/DWD缓存和位置语义、真正跨GPU Ring、indexed sparse/Spark及通信重叠仍待I06/I10/I11等任务验证。

## F04 — 多 GPU 并发

| ID | 功能 | 任务 | 范围 | 完成条件 |
|---|---|---|---|---|
| F04.01 | 单卡 streaming 正确性基线 | I05,I08 | 核心 | 容量受限时显式分阶段/权重流式加载；最小生成 |
| F04.02 | 原生 C++ Device/Communicator、NCCL P2P/All-to-All/AllGather/AllReduce | R15,I07 | 核心 | 同序 collective、正确 rank/device、异常与超时退出 |
| F04.03 | Ulysses2/4、4+2 设备分配 | R13,I07 | 核心 | 两/四卡等价；四张卡同层 DiT 并行，辅助组件分配 |
| F04.04 | Ulysses6 | I09 | 核心 | 56 heads 补齐60、全局有效 token 截断、逆交换、六卡同层计算 |
| F04.05 | FSDP-style 权重分片 | I08 | 核心 | 压缩格式 gather、分片边界、空模态同序参与 |
| F04.06 | Ring6、USP/Ulysses2×Ring3、混合 TP/SP | I10 | 候选 | 同条件与 Ulysses 对比；非整除 head/FFN/旋转组约束正确 |
| F04.07 | TP2/TP4 等 Tensor Parallelism | I10 | 候选 | 独立性能/数值对照；不直接套用 TP6 |
| F04.08 | NVLink/SYS 拓扑感知调度 | R15,I10 | 候选 | 实测组内/跨组通信，rank mapping 与调度收益 |

目标是单个生成任务的同层并发，不把仅用于模型容量的按层切分或独立请求并发当成六卡加速。六卡不预设必然快于四卡。

## F05 — 显存、内存与模型驻留

| ID | 功能 | 任务 | 范围 | 完成条件 |
|---|---|---|---|---|
| F05.01 | Sharded Weight Store、按层 Weight Streaming | I05,I08 | 核心 | 模型可在每卡预算内执行；压缩权重布局与设备归属正确 |
| F05.02 | 异步 Prefetch、Double Buffering、Workspace Reuse | I02,I08 | 核心 | stream/event 依赖、复用及峰值验证 |
| F05.03 | Model Residency、Qwen/DiT/VAE Component Offload | I05,I06,I08 | 核心 | 真实 CPU/GPU 预算、分阶段分配、无无谓重复传输 |
| F05.04 | Pinned Memory Budget、NUMA-aware allocation | I01,I08 | 核心 | 真实 DRAM 限额与 OOM/fallback |
| F05.05 | FP16 热权重缓存、Prepared Weight Cache | I08,I11 | 候选 | identity/device/rank/LoRA/版本/布局 cache key、失效与实际收益 |
| F05.06 | replicated / local-sharded / global-sharded / CPU streaming 策略 | I08,I10 | 候选 | 实测显存、通信与速度后选择；两组三卡是候选映射 |

## F06 — 模型与生成能力

| ID | 功能 | 任务 | 范围 | 完成条件 |
|---|---|---|---|---|
| F06.01 | 标准 H3 20B / Ref2VA / Hybrid、原采样器 | I05,R12V | 核心 | 真实 checkpoint、逐层对照、固定生成参数 |
| F06.02 | Qwen3-VL 32B 文本/视觉 INT8 | I06 | 核心 | 语言/视觉编码及 KV cache；真实条件输入 |
| F06.03 | Qwen INT4，包括本机 packed ConvRot | R12V,I06 | 核心 | 核对 W4G32 与外部 H256 W4 格式；兼容 loader 或数值验证转换 |
| F06.04 | Video VAE encode/decode、时空 tile | I06 | 核心 | 原 FP16 权重参考与压缩格式路径；SM70 Conv3D/Attention；真实帧输出 |
| F06.05 | Image VAE | I06 | 核心 | 图像解码及原始像素/质量对照 |
| F06.06 | Audio VAE | I06 | 核心 | FP32 基准、编码/解码、音轨正确 |
| F06.07 | LoRA/Adapter（fold/branch、Turbo 等） | I02,I03,I05,I06 | 核心 | 权重融合/低秩支路、缓存与质量回归 |
| F06.08 | DWD / Refiner | I05,I06 | 核心 | 原模型合同、索引及对应功能实测 |
| F06.09 | 文生图、文生视频、图生视频、参考图视频、音视频 | I05,I06,I13 | 核心 | 上游实际支持的各生成模式逐项端到端验收 |
| F06.10 | POWER9 FFmpeg/x264、媒体封装、音画同步 | I06,I13 | 核心 | 原始帧/编码输出与音轨完整性 |
| F06.11 | HyperFlow 14B、低秩结构、双时间步 | I12 | 扩展 | 独立 variant 合同，不假定标准50层 H3 loader 可直接读取 |
| F06.12 | Qwen/VAE 并行与时序 halo/分片边界 | I12 | 扩展 | 等价结果、质量、跨卡收益 |

不扩大到新编辑器、Web UI 或训练系统；保留上游已有 CLI/API 和模型语义。Video VAE FP16 decoder 与 INT8 转换的具体选择仍需验证，不强制同时引入两个重复后端。

## F07 — 高级性能优化

| ID | 功能 | 任务 | 范围 | 完成条件 |
|---|---|---|---|---|
| F07.01 | W8A16/W4A16/FP4 融合与专用 GEMM | R10V,I11 | 候选 | 同条件数值及真实生产 shape 性能胜过基础路径 |
| F07.02 | Fused SwiGLU/Norm/RoPE | I11 | 候选 | 正确性、显存、吞吐增益；明确 fallback |
| F07.03 | Sparse Attention 计算优化 | R16,I11 | 候选 | 原 Spark 数学/模型质量与实际收益 |
| F07.04 | CUDA Graph | I11 | 候选 | 捕获/重放、稳定地址、shape/cache 生命周期及加速 |
| F07.05 | 异步通信流水线、缓存/预取、NVLink 优化 | I08,I10,I11 | 候选 | 算子、通信与整任务分项实测 |

本节对应前面能力的优化实现，不重复统计。只有证明正确性和性能收益后才纳入生产路径；不得因追求性能更换任务或降低生成质量。

## F08 — 性能评价与验收

| ID | 功能 | 任务 | 范围 | 完成条件 |
|---|---|---|---|---|
| F08.01 | 算子性能 | I02,I03,I04,I13 | 核心 | GEMM TFLOPS、解码耗时、Attention 吞吐、实际 TC 证据 |
| F08.02 | 资源效率 | I01,I08,I13 | 核心 | 每卡峰值显存、真实 CPU DRAM、传输量、GPU 利用率 |
| F08.03 | 多卡性能 | R15,I07,I09,I10,I13 | 核心 | 1/2/4/6卡同条件延迟、带宽、加速比、并行效率 |
| F08.04 | 数值、生成质量、音画同步 | I02–I06,I13 | 核心 | 逐层误差、同 checkpoint/seed/采样、媒体质量 |
| F08.05 | 冷/warm、连续生成、错误恢复、兼容回归 | I13 | 核心 | 可重放的实际通过/失败/未测证据 |
| F08.06 | 持续版本化性能报告 | 所有相关任务 | 核心 | 每次改动保留基线、命令、配置、实际结果及限制，写入 benchmarks/ |

验收按 [VALIDATION.md](VALIDATION.md) 和 [benchmarks/README.md](benchmarks/README.md) 执行；未设未经实测的最终速度目标。每个任务更新 FEATURES、ROADMAP、CHANGELOG，并在该能力涉及性能/质量时链接报告。
