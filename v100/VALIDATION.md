# V100 correctness and acceptance

本文件是开发验收规范；实际执行记录写入 FEATURES、CHANGELOG 与 benchmarks/。遵循上游 AGENTS.md 以及 docs/DEVELOPMENT.md、CODING_STYLE.md、PERF_ENGINEERING.md。

## 验收层级

| 层级 | 要求 |
|---|---|
| L1 — Build | 干净 checkout、固定依赖、SM70对象及目标链接通过；现代 arch 不被破坏 |
| L2 — Execution | 实际设备运行、无非法指令/trap/OOM/deadlock；错误和 fallback 明确 |
| L3 — Correctness | FP32/FP64 reference、真实 shape/权重、逐层误差、边界、生成质量 |
| L4 — Performance | 固定条件下的实际 kernel/端到端耗时、显存、通信、Tensor Core 证据 |
| L5 — Stability | 重复请求、冷/warm、缓存失效、并发与失败恢复、媒体完整性 |

不可由 L1 推出 L2–L5。按特性定义需要通过的层级；若平台无 profiler 或现代 GPU，明确未验证部分，不填写虚构数字。性能优化除正确性外必须有同条件前后实测。

## 测试覆盖

| 子系统 | 最小必测内容 |
|---|---|
| Build/Dispatch | 架构 guards、非法配置、旧/新标准库、真实链接、现代 GPU 路径 |
| Codec/Linear | 全 nibble/code 范围、scale/rotation/SVD/LoRA、极端激活、bias、stride、partial tile、实际 H3 N/K/M |
| Attention | D64/72/128、causal/full/segment、GQA、prefix/varlen、padding、RoPE、LSE、全 mask/空分片 |
| VMM/Memory | alloc/grow/release、错误、重复请求、跨设备 ownership、真实 CPU NUMA |
| Distributed | 1/2/4/6 rank 一致性、56→60 heads、Token padding 截断、空模态、通信顺序/失败退出 |
| Model/Codec | 固定权重与 seed 的逐层/最终输出、采样器、原始帧/视频/音轨、音画同步 |
| Performance | warmup/重复次数、P50/P95 或明示均值、时延、吞吐、峰值显存/CPU RAM、通信及 decode 分项 |

数值门限在真实 reference 建立后按具体算子确定。合成 FP64 数学等价不等于真实 FP16 误差为零。固定 prompt、seed、checkpoint hash、LoRA、分辨率、帧数、fps、采样器、步数、CFG、参考条件及精度，不通过降低质量或改变任务换取性能。

## 每个任务提交前

1. 检查原生改动符合上游指南；执行适用的构建、单测、运行验证及 `python3 scripts/perf_lint.py`。记录实际命令、退出码和未执行项。
2. 更新 ROADMAP 中的任务/依赖、FEATURES 中的真实状态；记录 CHANGELOG。
3. 性能/显存/通信/质量相关改动必须新增或补充 `benchmarks/` 中的报告（见模板），保留旧基线，不覆盖历史结果。
4. Git 检查不包含模型、凭证、生成媒体、巨大日志及 ignored research/。验证结果与任务独立提交；不主动 push、不替换现有生产环境。
