# V100 platform and compatibility contract

更新：2026-12-05。正式开发约束及已知阻塞。以目标实际源码/实测为准，候选实现不等同已支持特性。

## 平台

| 项目 | 基线 |
|---|---|
| CPU / OS | POWER9 ppc64le / Debian 12 |
| GPU | 6 × Tesla V100-SXM2-16GB，SM70 |
| 实际 CUDA 可见显存 | 15.75 GiB/卡；94.5 GiB 合计，非共享连续显存 |
| 拓扑 | GPU 0–2、3–5 各自 NV2；跨组 SYS |
| CPU RAM | 约63.51 GiB；CPU NUMA 0、8，HBM NUMA 250–255 不计入 CPU DRAM |
| CUDA / GCC | 12.4.131 / 12.2 |
| CMake | 3.31.10 可用；系统3.25.1低于上游最低3.28 |
| NCCL / cuDNN | 既有环境记录2.27.7 / 8.9.7.29 |
| VMM | 6卡独立探针通过，2MiB物理映射粒度、48GiB VA保留 |
| 格式化 | fmt 12.1.0，来源 commit 407c905e45ad75fc29bf0f9bb7c5c2fd3475976f；独立C++20测试通过 |

工具链不需要升级到 CUDA12.8。保留原环境；具体依赖版本在每次 benchmark 报告记录。NUMA 编号为当前硬件观测，不应写死于通用生产代码。历史 PPC x264 汇编故障需通过原始帧与媒体输出对照验证。

## 上游编译基线

基准 `a6e34eb71180dbb56a0b331d88e8c6cef2b28299`，SM70 CMake configure 通过；44 个 CUDA 编译单元：27 生成对象、13 PTX 失败、3 标准库失败、1 架构排除。未全链接、未运行生产后端。

| 类别 | 路径（相对 native/src） |
|---|---|
| 现代 PTX 阻塞（13） | kernels/attn/dense.cu；kernels/attn/spark/{exact,reblock,route}.cu；kernels/flash/flash.cu；kernels/linear/{int4_gemm,int4_quant,int4_swiglu,w4a8_gemm,w4a8_swiglu}.cu；models/h3/kernels/{dwd_kernels,video_vae_attn,video_vae_w4a4}.cu |
| std::format 阻塞（3 CUDA 单元） | kernels/linear/calibrate_int4.cu；models/common/hessian.cu；plan/cache.cu |
| Blackwell 独立（1） | kernels/linear/nvfp4_gemm_120a.cu |
| 编译成功但有明确运行风险 | int8.cu、bf16.cu、nvfp4_quant.cu、convolve.cu、w4a4_c.cu；SM80/120、BF16 GEMM及缺失依赖不能直接执行 |

17 个 native 源/应用文件使用 <format>；兼容层需处理标准库与 cache-key 格式。SM70 无原生 BF16/INT8/INT4/FP8/FP4 Tensor Core；ldmatrix、cp.async、cvt.pack 等现代指令必须隔离/替换。FP16 compute 应使用 Volta fragment/MMA 或已验证的库 GEMM，不能机械改 PTX。

I01.2 更新：GCC12 下采用固定 fmt12.1.0 静态依赖及统一 h3::format，17个相关源/调用方实际编译通过，原3个 CUDA 标准库阻塞已解除；上述表为上游未修改基线，不覆盖历史。实现/验证见 [features/I01.2-format.md](features/I01.2-format.md)。现代 PTX 及完整链接/设备运行仍待后续任务。

I01.3 更新：明确 SM70 独立 foundation（core/layout/gpu 及相关测试），现代推理目标暂不构建，不用空 stub 替代；当前 gpu::pick 与 supported 拒绝 pre-SM80 推理，设备查询仍正常。实际干净构建36步完成，V100 gpu_read 通过；SM86 配置及三个相关 host 对象通过。混合70/现代架构暂拒绝。见 [实施记录](features/I01.3-foundation.md)。完整推理及真实SM70计算尚未支持。

I01.4 更新：SM70 foundation 纳入原生 h3_kernels（现仅共享 blas.cpp），真实 linear::dense_gemm 使用 cuBLASLt FP16→FP32 在V100通过。全新构建40步，八组H3矩阵维度合成输入抽样误差均0；真实权重解码和模型执行仍待后续任务。见 [实施记录](features/I01.4-dense-gemm.md) 与 [性能报告](benchmarks/2026-12-05-I01.4-dense-gemm.md)。

I01.5 更新：Linux POWER host_mem_info 只计入允许且符合当前绑定策略的CPU-bearing节点，使用保守MemFree及cap；huge-page buddy 同样过滤。实际默认/双CPU节点为63.51GiB，单节点分别约31.74/31.77GiB。Heap/Arena/Stream/Event 六卡owner、reset/rebind/restore及销毁测试通过，实际各卡free回归原值。仍建议按本机启动numactl --membind=0,8；非全局强制绑定或cgroup预算。见 [实施记录](features/I01.5-memory-ownership.md) 和 [内存实测](benchmarks/2026-12-05-I01.5-memory.md)。

I01.6 更新：I01 foundation已完成，修复core_io脏页导致的冷缓存测试问题及GCC12警告。干净构建40步、5静态库/11测试，9通过、2缺上游fixture跳过、0失败，4 GPU L0通过；SM86相关28步和4 CPU测试通过，未做现代GPU运行。见 [最终验收](features/I01.6-regression.md)。当前SM70仅foundation可用，未实现完整H3；继续I02。

## 权重兼容性初步基线

所有8个文件的 header/offset/size 检查无错误。以下仅为特定结构合同调查，并非完整 loader 运行或模型质量验收。

| 模型 | 检查数 / 不匹配 | 首版选择或限制 |
|---|---|---|
| H3 Ref2VA INT8 | 930 / 0 | 首选真实 DiT 参考；200个H256 ConvRot Linear |
| H3 Hybrid INT8 | 930 / 0 | 结构匹配，模型内容不同，单独测试 |
| Cobijada INT8 | 930 / 200 | 缺少所需 comfy_quant tensor；不得伪造元数据 |
| HyperFlow 14B INT8 | 942 / 942 | 原 loader root 不匹配，另有低秩/层数/双时间差异 |
| Qwen3-VL 32B INT8 | 1252 / 0 | 首选；350个 INT8 H256 Linear，BF16视觉/embedding |
| Qwen3-VL 32B INT4 | 1252 / 700 | ComfyUI packed H256 W4A4 与 Tela 从 INT8 转内部 W4G32 的路径不兼容 |
| Video VAE FP16 | 576 / 288 | 144个 F16 decoder Linear 与当前 I8+scale loader 不匹配；候选原生 FP16 decoder |
| Audio VAE FP32 | inventory only | 917 tensors，完整 schema、FP32/TF32 dispatch 待验 |

真实 H3 的 QKV [21504,5376]、out [5376,7168]、FC1 [28672,5376]、FC2 [5376,14336]。原 Ref2VA/Hybrid 的 quant payload 精确为 `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`。不得忽略 Scale、H256、Smooth、SVD、LoRA 或替换权重语义来跑通。

## 参考与实施决策

- 计算：本机 GGML SM70 / 1Cat W8A16、Tela 自己的量化 codec、NInfer/TurboMind 的分块与融合思路；第一阶段 FP16 GEMM/FP32 epilogue，不先引入整个依赖引擎。
- Attention：本机 GGML、独立 Volta Flash Attention；覆盖 D64/D72/D128、实际 mask/stride、GQA/KV cache，LSE 与稀疏语义独立验。
- 多卡：edge-dit C++ collective、Raylight H3 token/head padding、YunChang Ring/LSE、NCCL tests。既有 ComfyUI 4+2 历史成功不代表 Tela Ulysses6 已通过。
- 内存：保留 CUDA VMM，按 CPU DRAM/每 GPU 预算；SP 与权重分片独立，比较 replicated/local-sharded/global-sharded/streaming。
- 所有复用代码必须先固定上游 URL/commit/file/license，保留版权与 NOTICE；不把 GPL 代码直接复制到 Apache 2.0 项目。旧路径、外部依赖及所有实际运行限制按任务继续核查。

I03.1 更新：Qwen3-VL 原packed INT4 350/350 元数据、形状和实际scale检查通过；所有scale在0.00018745601119007915–0.17127051949501038之间。该格式不等于Tela native signed groupwise Walsh INT4或Qwen W4G32。未在已检查本机权重中找到native SVDQuant、NVFP4或FP8独立checkpoint。具体支持边界见 [I03.1格式合同](features/I03.1-codec-contract.md)。

I03.6 更新：实际Qwen packed INT4 350/350投影FP64抽样通过，14生产shape实测Lt HMMA；native INT4/SVDQuant/NVFP4/FP8软件计算与合成SVD已验，缺对应真实文件，完整验收保留阻塞。参见 [I03.6](features/I03.6-real-qwen-int4.md)。

R11V 更新：本机 GGML CUTLASS/FlashInfer D128 与外部 FA CUTLASS 头文件均实际 SM70 编译运行；FA 验证 D64/72/128、GQA、矩形与 bottom-right causal、FP32 LSE。原 GGML wrappers 无 mask/LSE，外部 FA/FlashInfer 有寄存器 spill；不采用整个依赖框架。见 [实测](benchmarks/2026-12-05-R11V-attention.md)，I04 原生实现待完成。
