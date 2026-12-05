# V100 benchmark and evaluation archive

本目录记录正式性能、正确性、资源及质量评价。历史结果保持不变；新实验使用独立文件。小型可复现探针位于 probes/；模型、原始媒体、巨大 trace 和临时日志放在 ignored build*/ 或外部目录。不得提交凭据、私有输入或完整模型。

## 已有报告

| 日期 | 报告 | 范围 |
|---|---|---|
| 2026-12-05 | [sm70-baseline](2026-12-05-sm70-baseline.md) | 前期独立 WMMA、GEMM、VMM、P2P capability、fmt；不是完整 Tela 性能 |
| 2026-12-05 | [I01.4 DenseGemm](2026-12-05-I01.4-dense-gemm.md) | Tela 生产 GEMM 两轮实测、H3维度、FP32输出、stride/alpha/beta；非完整推理 |
| 2026-12-05 | [I01.5 memory](2026-12-05-I01.5-memory.md) | CPU-only NUMA预算、单/双节点绑定、六卡实际资源归属与显存回收 |
| 2026-12-05 | [I01.6 regression](2026-12-05-I01.6-foundation-regression.md) | I01最终干净构建、全部已注册测试、六卡内存回收、冷/热I/O及GEMM重跑 |
| 2026-12-05 | [I02.1 W16A16](2026-12-05-I02.1-w16a16.md) | 原生FP16/BF16→FP32、真实shape、合成数据 |
| 2026-12-05 | [I02.2 plain W8A16](2026-12-05-I02.2-w8a16.md) | 普通INT8/FP32 scale、真实QKV shape，非H256 |
| 2026-12-05 | [I02.3 H256](2026-12-05-I02.3-h256.md) | H256原域等价、宽范围与QKV合成实测 |
| 2026-12-05 | [I02.4 FP32 epilogue](2026-12-05-I02.4-epilogue.md) | rank4 LoRA、分段gate与宽范围SwiGLU逐项正确性，无吞吐主张 |
| 2026-12-05 | [I02.5 prepared chunks](2026-12-05-I02.5-prepared-chunks.md) | QKV M1025，chunk256尾块、显存预算与warm复用 |

| 2026-12-05 | [I02.6 real Ref2VA](2026-12-05-I02.6-real-ref2va.md) | 50主Block/200 INT8投影/8大矩阵HMMA实测及干净回归；[逐投影CSV](2026-12-05-I02.6-real-ref2va.csv) |

| 2026-12-05 | [I03.1 codec contract](2026-12-05-I03.1-codec-contract.md) | 真实Qwen INT4 scale及checkpoint inventory，只读CPU调查 |

| 2026-12-05 | [I03.2 INT4](2026-12-05-I03.2-int4-a16.md) | 真实H3/Qwen shape、signed nibble、Walsh/ConvRot，合成数据 |

| 2026-12-05 | [I03.3 NVFP4](2026-12-05-I03.3-nvfp4-a16.md) | E2M1/UE4M3全码值、H16、尾block、生产QKV合成GPU |

| 2026-12-05 | [I03.4 FP8](2026-12-05-I03.4-fp8-a16.md) | E4M3FN/E5M2全编码、实际H3 shape合成数据 |

| 2026-12-05 | [I03.5 Smooth/SVD](2026-12-05-I03.5-svd-a16.md) | native布局/fold、低秩叠加、真实shape合成GPU |

| 2026-12-05 | [I03.6 real Qwen INT4](2026-12-05-I03.6-qwen-int4.md) | 350真实投影/14生产shape/干净回归；[逐投影CSV](2026-12-05-I03.6-qwen-int4.csv)、[大矩阵CSV](2026-12-05-I03.6-qwen-int4-bench.csv)；native/FP8真实权重缺失 |

| 2026-12-05 | [R11V Volta attention references](2026-12-05-R11V-attention.md) | 三后端独立编译/生产shape/causal GQA LSE能力及spill |

| 2026-12-05 | [I04.1 native D128](2026-12-05-I04.1-volta-dense.md) | 原生WMMA FP32 O、两轮优化对照、生产shape |

| 2026-12-05 | [I04.2 D64/72/GQA](2026-12-05-I04.2-gqa-strides.md) | 原生多维度、GQA、stride/padding/wide-range与生产shape |
| 2026-12-05 | [I04.3 mask/LSE](2026-12-05-I04.3-mask-lse.md) | 因果、区间、prefix、空分片、FP32 LSE及单卡分片合并 |
| 2026-12-05 | [I04.4 norm/RoPE](2026-12-05-I04.4-norm-rope.md) | FP32归一化、QKV准备、V缩放和恢复、生产shape |
| 2026-12-05 | [I04.5 nn integration](2026-12-05-I04.5-nn-f32.md) | 组合计算链、分段gate、Ctx scratch与生产shape |
| 2026-12-05 | [I04.6 real Ref2VA](2026-12-05-I04.6-real-ref2va.md) | 原始H256 INT8、首尾Block权重与4096-token抽样FP64，最终回归 |

## 比较规则

- 固定硬件、实际 GPU/rank 绑定、驱动、工具链、代码 commit、权重及输入、计算精度、通信策略、采样与输出规格；不混合模型、分辨率、蒸馏/步数或 cold/warm 比较。
- 算子记录实际 shape、dtype、workspace、反量化是否计时、warmup、repeats、计时边界、误差和 profiler/SASS 证据。仅有计算时间不能冒充整体生成时间。
- 端到端记录加载/编码、逐步 DiT、VAE、视频编码、总耗时、GPU peak、实际 CPU DRAM、OOM/fallback/通信，报告质量与完整性。
- 多卡报告同时记录 rank mapping、NVLink/SYS、NCCL/P2P 实际吞吐、单任务延迟、加速比及效率；capability 不等于带宽，理论峰值不等于实测。
- 不用未测试的形状填图或外推为实测；失败或缺失保留明确 N/A。样本数不足则写明局限。

## 新报告模板

建议文件名 YYYY-MM-DD-<task-id>-<subject>.md。同日重跑增加 run ID，不覆盖原数据。

```md
# <Task ID> — <subject>

Date / run ID:
Code commit / dirty state:
Reference commit / baseline report:
Hardware / GPU map / clocks / NUMA:
Driver / CUDA / compiler / NCCL:
Model identity / hash or synthetic input / seed:
Configuration / dtype / shapes / warmup / repeats:
Commands / exit codes / evidence location:
Timing boundary / units / sample count:

| Metric | Baseline | Candidate | Delta | Notes |
|---|---:|---:|---:|---|

Correctness and quality:
Memory and communication:
Profiler / actual kernel evidence:
Failed / not run / limitations:
Decision and next experiment:
```

任何跨版本或跨平台不可比的历史记录标注为 contextual reference，不计算误导性 speedup。涉及新特性或性能的任务完成前，应在 FEATURES/CHANGELOG 中链接对应报告。
