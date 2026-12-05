# V100 implementation roadmap

更新：2026-12-05。唯一正式开发计划；`research/08-backlog.md` 保留为前期研究历史。优先级 P0 为关键路径，P1 为完整模型/并行，P2 为优化；任务 ID 沿用研究阶段，以便追踪原始证据。

## 已完成的前置工作（不等于生产实现）

| ID | 成果 | 证据 |
|---|---|---|
| R01–R06 | AC922 平台、模型、历史工作流、源码与上游基准调查 | COMPATIBILITY.md |
| R08/R10/R11 | W8A16、NVFP4、SM70 Attention 关键参考源码与接口审计 | COMPATIBILITY.md |
| R09/R09V | 44 CUDA 单元盘点；43 个非 Blackwell 单元实编 | 27 对象、16 失败、1 架构排除 |
| R12 | 8 个实际 checkpoint 的结构和元数据初步核对 | COMPATIBILITY.md |
| R14 | 独立 WMMA/GEMM、六卡 VMM、fmt C++20 实测 | benchmarks/2026-12-05-sm70-baseline.md |
| R17/R18 | 外部参考项目清点与关键实现审计 | 本机 research/；目标代码复用前固定来源和许可 |
| R11V | 三个Volta Attention参考后端独立实编实测；Mask/LSE/stride能力与限制 | [报告](benchmarks/2026-12-05-R11V-attention.md) |
| CPU references | H256/NVFP4 数学及 Ulysses 1/2/4/6、Ring LSE 合同 | benchmarks/probes/ |

## 已完成实施任务

| ID | 结果 | 证据 |
|---|---|---|
| I01 | VERIFIED：SM70 foundation，六个子任务全部完成，M1达成（非完整推理） | [最终验收](features/I01.6-regression.md) |
| I02 | VERIFIED：六子任务完成；原生A16与真实Ref2VA 200投影/8个大矩阵验收 | [最终验收](features/I02.6-real-ref2va.md) |
| I04 | VERIFIED：六子任务完成；native Volta Attention/FP32 Norm/RoPE/A16 NN计算链，真实Ref2VA第0/49层权重与4096-token验收 | [最终验收](features/I04.6-real-ref2va.md) |

## 剩余任务（17 项）

以下各项当前均为未完成。验收条件须细化为可复现测试，完成时更新 FEATURES 与 CHANGELOG。不能以编译单元成功或独立 probe 通过代替引擎验收。

| ID | 优先级 | 任务 | 依赖 | 完成条件 |
|---|---|---|---|---|
| R07 | P0 | 核对旧 h3test 路径/软链接与当前工具链 | R01 | 只读确认真实路径及可复用构建，避免盲跑脚本 |
| R10V | P0 | NVFP4 HMMA/TurboMind 真实大矩阵复验 | R10,R14 | GPU正确性、依赖编译、吞吐、显存、许可 |
| R12V | P0/P1 | 真实tensor数据、完整loader与量化格式补充验证 | R12 | Ref2VA主DiT 200个W8A16及Qwen packed INT4 350个投影已验（I02.6/I03.6）；余完整loader、Video FP16/INT8、Audio完整schema与LoRA；按需INT4/NVFP4真实权重与codec，保留原文件 |
| R13 | P0 | 本地 Raylight 四+二并行及数值调用链 | R03 | 逐阶段标注 token/模态/时间/精度/collective，确定可移植算法 |
| I03 | P0 | 低比特A16实现完成；仅余真实native/FP8验收（BLOCKED） | R10,R12,I02 | 补充实际校准native INT4/SVDQuant、NVFP4、FP8文件并独立逐投影验证；Qwen 350/350及合成已验 |
| I05 | P1 | 单 Block 与最小端到端 H3 | I02,I04 | 逐层对照及小尺寸真实输出；单卡容量不足用明确 streaming |
| I06 | P1 | Qwen3-VL、Image/Video/Audio VAE 与 PPC codec | I01,I05 | 逐组件验证，原帧和媒体对照、音画正确 |
| R15 | P1 | NCCL P2P/All-to-All/AllGather 实测 | R07 | 组内/跨组吞吐、时延、rank绑定与失败行为 |
| I07 | P1 | 原生 Device/Communicator、4+2 Ulysses4 | R13,R15,I04 | 单/多卡一致，真实四卡同层并行、无死锁 |
| I08 | P1 | 压缩权重分片/异步预取 | I07 | 显存预算、缓存生命周期、局部/全局 gather 通过 |
| I09 | P1 | 六卡 Ulysses padding | I07,I08 | 56→60 heads、token padding正确；6卡同时计算、实测速度 |
| R16 | P1 | Spark 稀疏与分布式兼容 | I04,I07 | 全局/局部 plan、mask与cache语义明确 |
| R19 | P1 | 补充Sana sol-engine分支、VSA/Spark内部、量化FSDP gather、外部column-major GEMM及缓存依赖 | R18 | 针对具体待移植接口固定来源、完成文件级许可与依赖审计；不安装整套环境 |
| I10 | P2 | Ring6、U2×R3、拓扑/权重策略比较 | I09 | 通信/计算重叠和真实任务对照，选合适模式 |
| I11 | P2 | Spark sparse / fused dequant GEMM / CUDA Graph | R16,I09 | 独立正确性、质量及性能增益，不破坏现有后端 |
| I12 | P2 | Qwen/VAE 并行与时序 Halo、其他 H3 variants | I06,I09 | 真实音视频、双时间、分片边界验收 |
| I13 | P2 | 完整 benchmark、稳定性、文档 | I06,I09 | 固定条件1/2/4/6卡、冷/warm、显存、失败恢复、质量及现代GPU回归 |

## I01 — 第一阶段实施拆分

I01 是下列六个已完成子任务的父项，已从一级剩余任务中移除。完整推理仍由后续任务实现。

| 子任务 | 内容 | 验收 |
|---|---|---|
| I01.1 | **完成**：固定基准、开发分支与 sm70 preset | 新建 feature/ac922-sm70；独立 native/build/sm70 配置成功；上游 presets 保留 |
| I01.2 | **完成**：GCC12 格式化兼容层与固定 fmt 依赖 | 17个相关源码/调用方编译；Core CPU 4通过、1缺fixture跳过；fmt12.1.0本地构建，见 [实施记录](features/I01.2-format.md) |
| I01.3 | **完成**：SM70 capability 与现阶段目标隔离 | 现有推理拒绝 pre-SM80；SM70 foundation 独立构建，现代 SM86 相关对象通过；见 [实施记录](features/I01.3-foundation.md) |
| I01.4 | **完成**：可链接 SM70 基础库与生产 DenseGemm | 全新构建40步，5静态库/11测试目标；V100 FP16→FP32 实测8个H3维度；见 [实施记录](features/I01.4-dense-gemm.md) |
| I01.5 | **完成**：Heap、NUMA、设备/Stream ownership | 真实CPU内存政策测试、六卡分配/恢复/拒绝错误归属/回收；[实施记录](features/I01.5-memory-ownership.md) |
| I01.6 | **完成**：构建/测试/perf-lint 回归 | 新构建40步，9通过/2缺fixture跳过/0失败，4个GPU L0通过；SM86相关28步及4CPU通过；[最终验收](features/I01.6-regression.md) |

## I02 — W16A16 / W8A16 implementation

I02 六个子任务均已验收并完成；不再计入一级剩余任务。使用统一 A16 FP32 输出接口，保留旧 BF16/现代量化 API，完整模型仍由 I04–I06 接入。

| ID | 内容 | 验收 |
|---|---|---|
| I02.1 | **完成**：FP16/BF16 A16计算、FP32恢复 | 实际V100、2个H3 shape、FP64对照、零spill；[记录](features/I02.1-w16a16.md) |
| I02.2 | **完成**：普通 INT8 signed codes / FP32 scale | 三组实机测试，QKV真实shape、零spill；[记录](features/I02.2-w8a16.md) |
| I02.3 | **完成**：H256 ConvRot、动态缩放、非有限值 | 65536基向量输出、宽范围与QKV实测；[记录](features/I02.3-h256.md) |
| I02.4 | **完成**：FP32 epilogue、residual/gate/SwiGLU、LoRA | H256 rank4分支与分段gate、宽范围MLP逐项验；[记录](features/I02.4-epilogue.md) |
| I02.5 | **完成**：分块执行、显式 prepared weight 复用 | QKV 1025/256分块全量一致、快照变更隔离、重准备及stream guard；[记录](features/I02.5-prepared-chunks.md) |
| I02.6 | **完成**：真实 Ref2VA INT8 权重与生产 shape 验收 | 200/200投影、12800抽样输出、8/8大矩阵HMMA、干净构建13通过/2跳过；[记录](features/I02.6-real-ref2va.md)；完整Block待I05 |


## I03 — Low-bit A16 implementation

I03 细化为六个独立子任务（不增加一级任务总数）。

| ID | 内容 | 验收 |
|---|---|---|
| I03.1 | **完成**：真实格式与布局合同 | 350个真实Qwen W4元数据、FP32 scale；Tela native INT4/NVFP4源合同，[记录](features/I03.1-codec-contract.md) |
| I03.2 | **完成**：两种 signed INT4 W4A16 | 256字节组合精确解码、三Walsh组、H3/Qwen生产shape HMMA；[记录](features/I03.2-int4-a16.md) |
| I03.3 | **完成**：NVFP4 E2M1、块/全局scale、H16 | 2032码值组合、尾部、NaN隔离、生产QKV；[记录](features/I03.3-nvfp4-a16.md) |
| I03.4 | **完成**：FP8 E4M3FN/E5M2 A16 | 全512编码、非有限隔离、实际H3 QKV/out shape；[记录](features/I03.4-fp8-a16.md) |
| I03.5 | **完成**：Smooth Scale、SVDQuant与LoRA | 6组实机、精确布局/fold、rank32/64/0、外部rank3、gate/快照/分块；[记录](features/I03.5-svd-a16.md) |
| I03.6 | **已验可用数据；BLOCKED**：缺独立native/FP8真实权重 | Qwen 350/350、44800抽样、14生产shape HMMA、干净构建16通过/2跳过；[记录](features/I03.6-real-qwen-int4.md)。仍需真实校准native INT4/SVDQuant、NVFP4与FP8文件 |

## I04 — SM70 dense attention and FP32 model primitives

I04 六子任务均已验收并完成，不再计入一级剩余任务。I03真实低比特文件缺失不阻塞本路线。R11V已实测三个参考后端；生产采用无外部运行时依赖的 native WMMA/online softmax 实现，参考后端只作为性能/能力基线。完整模型Block、真实条件及生成由I05/I06验收。

| ID | 内容 | 验收 |
|---|---|---|
| I04.1 | **完成**：原生D128 dense attention | 768 fragment坐标、矩形尾部、生产shape、FP32 O及零spill；[记录](features/I04.1-volta-dense.md) |
| I04.2 | **完成**：D64/72/128、GQA与stride | D72内部80维、完整小shape对照、wide V、实际Qwen64/8头；[记录](features/I04.2-gqa-strides.md) |
| I04.3 | **完成**：Mask、有效长度、segment、LSE | causal offset/valid lengths/row ranges、prefix及空key/全mask、FP32自然对数LSE、分片合并；18组实机及6入口零spill，[记录](features/I04.3-mask-lse.md) |
| I04.4 | **完成**：FP32 RMSNorm/AdaNorm、QK Norm/RoPE | H3 packed QKV及48对split-half RoPE，动态V缩放/恢复；9组GPU、生产shape、8入口零spill，[记录](features/I04.4-norm-rope.md) |
| I04.5 | **完成**：FP32 nn Attention/Linear/MLP集成 | Ctx measure/replay、dense plan guard、gate/residual；3组实机、4096×5376生产shape；[记录](features/I04.5-nn-f32.md) |
| I04.6 | **完成**：真实Ref2VA投影接入、生产尺寸及回归 | 第0/49层真实权重，3-token全独立FP64及4096-token抽样参考；20通过/2原fixture跳过/0失败，14入口零spill、SM86编译；[最终验收](features/I04.6-real-ref2va.md) |

## 执行顺序

I01 → I02（原 Ref2VA INT8 真实权重）→ I03 / I04 → I05 / I06 → I07 / I08 / I09 → I10 / I11 / I12 → I13。R07、R12V、R11V、R13、R15 等按依赖独立推进。不要等到高级融合/稀疏优化才建立基础正确性。

特别注意：完整 H3 至少需要 D128 DiT、D128 GQA Qwen 文本、D72 Qwen 视觉、D64 VAE/DWD，以及真实音视频 codec 验收。先取得可重放的单 Block/最小任务基准，再从已经验证过的历史四卡+两辅助卡方案扩展 Ulysses6。六卡方案和吞吐尚未实测。

## 开发里程碑（M1–M7）

里程碑用于判断实际可交付能力，不重复计算一级任务。M1已完成，M2–M7待完成；高级候选不要求为了凑齐列表而全部实现。

| ID | 里程碑 | 验收标志 |
|---|---|---|
| M1 | **完成**：基础支持 | I01：POWER9/SM70 foundation干净编译、链接、实机回归，明确未实现能力 |
| M2 | **部分验收**：核心计算 | I02/I03计算实现及真实INT8/packed INT4通过；native SVD/FP4/FP8真实文件缺失，完整M2阻塞 |
| M3 | 单卡生成基线 | I04–I06：标准 H3 最小真实音视频生成，单卡阶段式 streaming/offload；完整编码/解码验收 |
| M4 | 四卡生成 | I07：Ulysses4、真实同层并行、音视频输出及与基线正确性对照 |
| M5 | 六卡生成 | I08/I09：压缩权重管理、Ulysses6、六张 V100 同层计算、实际性能 |
| M6 | 高性能版本 | I10/I11（必要时 I12）：稀疏、融合、缓存及通信优化经同条件实测获益；不采纳无收益候选 |
| M7 | 稳定版本 | I13：已声明支持范围的质量、性能、连续运行、失败恢复和兼容回归 |

扩展模型与组件（I12）单独记录支持范围，不能用标准 H3 已通过代替 HyperFlow 等变体验收。详见 [FEATURE_SCOPE.md](FEATURE_SCOPE.md)。


## 当前下一步

R11V、I04.1–I04.6全部完成，17项一级任务。I03真实权重验收仍阻塞，不阻塞标准Ref2VA INT8路线。下一步I05：接入真实H3 Block、原始时步/模态调制、完整loader与逐层参考，再推进单卡最小生成；R07/R13/R15可独立推进通信前置工作。

## 任务完成记录约定

每次提交前核对：任务 ID、实际改动文件、验证命令与退出状态、通过/失败/未运行的测试、性能报告（如适用）、剩余具体任务及建议下一步。提交信息引用任务 ID；历史 commit 通过 git log 追踪，禁止伪造 commit 哈希或声称未运行的测试已通过。
