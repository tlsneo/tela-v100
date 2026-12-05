# Tela V100 / AC922 development

本目录是 V100 (SM70) / POWER9 (ppc64le) 移植的正式、纳入 Git 版本控制的开发档案。目标是在不重写 Tela 引擎、不改变 checkpoint 数学语义的前提下，支持 Volta FP16 Tensor Core、低比特权重及 AC922 六卡并发生成。

上游基准：Tela v0.4.10，`a6e34eb71180dbb56a0b331d88e8c6cef2b28299`。
初始化日期：2026-12-05。

## 文档入口

| 文件 | 职责 |
|---|---|
| [ROADMAP.md](ROADMAP.md) | 实施计划、任务 ID、依赖、剩余任务、下一步 |
| [FEATURES.md](FEATURES.md) | 特性清单、支持范围、实现与验证状态 |
| [FEATURE_SCOPE.md](FEATURE_SCOPE.md) | 八大模块的逐项功能、稳定能力ID、任务映射及验收边界 |
| [COMPATIBILITY.md](COMPATIBILITY.md) | 工具链、硬件、权重格式、已有编译阻塞和技术决策 |
| [VALIDATION.md](VALIDATION.md) | 正确性、性能、质量、稳定性与完成条件 |
| [CHANGELOG.md](CHANGELOG.md) | 按日期记录每个任务完成内容、测试和限制 |
| [benchmarks/README.md](benchmarks/README.md) | 性能评价规范、结果索引及报告模板 |
| [benchmarks/2026-12-05-sm70-baseline.md](benchmarks/2026-12-05-sm70-baseline.md) | 实施前的真实 GPU 基线 |
| [benchmarks/probes/](benchmarks/probes/) | 已有独立实测探针及 CPU reference，可用于干净 checkout 重放 |

## 开发档案规则

- `research/` 是本机原始研究材料和探索性脚本，Git 忽略。保留其文件，但不把它作为正式计划、功能状态或性能评价的唯一来源。
- `v100/` 是开发记录的唯一正式入口；所有重要结论、特性、验收证据、性能评价均须同步到本目录。不得依赖 ignored research/ 或特定服务器的绝对路径才能复现实验。
- 生产 C++/CUDA 代码继续位于 `native/`；生产测试继续遵循现有测试布局。此处的 probes 是独立研究基线，并非生产后端或代替正式测试。
- 每个可独立验收的任务使用稳定 ID；实现前更新计划，实现后更新特性、验证记录和变更日志，涉及性能时新增 benchmark 报告。验证通过后独立提交；失败或未验证须如实记录。
- 正式版本控制只保留精简报告、可重放小型测试与必要的结构化数据。生成视频、模型、临时编译产物、大日志、系统凭据留在忽略目录或外部路径，不提交。
- 遵循根 [AGENTS.md](../AGENTS.md) 及上游编码、性能和测试规范；不降低现有模型质量或破坏现代 GPU 后端。

当前状态：I01.1/I01.2 已完成（SM70 preset 与 host format 兼容），基础库和 scoped Core 测试已验证；生产 SM70 计算后端尚未实现。下一步 I01.3，见 ROADMAP；具体实现见 [features/I01.2-format.md](features/I01.2-format.md)。
