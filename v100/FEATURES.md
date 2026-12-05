# V100 feature registry

更新：2026-12-05。记录目标特性、实际实现范围和证据。本表只在生产代码及相应验收完成后标记为 VERIFIED。独立探针通过另记为 PROBE，不代表 Tela 已具备此功能。

状态：PLANNED（未实现）；IN_PROGRESS（实施中）；IMPLEMENTED（代码完成但验收未齐）；VERIFIED（明确范围内通过生产测试）；BLOCKED（有具体阻塞）；PROBE（独立基线证据，生产实现仍未完成）。

## 生产特性

| ID | 特性 | 状态 | 目标/限制 |
|---|---|---|---|
| I01 | POWER9 / CUDA12.4 SM70 构建与 capability | VERIFIED | 六子任务全部完成；限当前foundation库、GEMM、内存/设备及适用测试。见 [最终验收](features/I01.6-regression.md)；完整推理、现代GPU运行仍未支持/未验 |
| I02 | W16A16 / W8A16 | VERIFIED | 六子任务完成：FP32输出、H256、LoRA/Gate/SwiGLU、分块与显式权重快照；真实Ref2VA 200/200投影、8/8大矩阵HMMA，见[最终验收](features/I02.6-real-ref2va.md)。限Linear/MLP计算层，不代表完整loader、DiT block或模型推理 |
| I03 | W4A16 / NVFP4 / FP8 / SVDQuant | IMPLEMENTED | I03.1 [合同](features/I03.1-codec-contract.md)、I03.2 [INT4](features/I03.2-int4-a16.md)、I03.3 [NVFP4](features/I03.3-nvfp4-a16.md)、I03.4 [FP8](features/I03.4-fp8-a16.md)、I03.5 [Smooth/SVD](features/I03.5-svd-a16.md) 已验；[I03.6](features/I03.6-real-qwen-int4.md) Qwen350/350、14生产shape、全量回归通过；独立native INT4/SVDQuant、NVFP4、FP8真实权重验收 BLOCKED，完整推理未实现 |
| I04 | Volta Dense Attention / FP32 NN | VERIFIED | 六子任务完成：[D128](features/I04.1-volta-dense.md)、[D64/72/GQA](features/I04.2-gqa-strides.md)、[mask/LSE](features/I04.3-mask-lse.md)、[FP32 Norm/QKV](features/I04.4-norm-rope.md)、[NN集成](features/I04.5-nn-f32.md)、[真实Ref2VA最终验收](features/I04.6-real-ref2va.md)。实际权重、合成激活；完整Block/loader/真实生成、分布式与稀疏仍待验 |
| I05 | 标准 H3 DiT | PLANNED | 单 Block、固定 seed、真实最小生成及逐层对照 |
| I06 | 完整编码与媒体解码 | PLANNED | Qwen 文本/视觉 GQA/D72；Image/Video/Audio VAE、D64/DWD、PPC 编码 |
| I07 | NCCL / Ulysses4 | PLANNED | 原生 C++ 通信与 local token；4+2 基线 |
| I08 | 分片权重与异步预取 | PLANNED | packed gather、局部/全局组、缓存版本及显存预算 |
| I09 | Ulysses6 | PLANNED | 56→60 heads、Token padding 截断、六卡同层并发 |
| I10 | Ring / 混合并行 | PLANNED | FP32 LSE merge、拓扑、真实 4/6 卡对照 |
| I11 | Spark / fused kernels / CUDA Graph | PLANNED | 保留原模型稀疏语义；通过独立正确性与收益测试 |
| I12 | 并行组件与模型变体 | PLANNED | Qwen/VAE 分片与时序边界、HyperFlow 低秩和双时间 |
| I13 | 质量、性能与稳定性 | PLANNED | 冷/warm、同配置 1/2/4/6 卡、失败恢复及现代 GPU 回归 |

I01、I02、I04 已分别按 foundation、A16 Linear/MLP、Volta Attention与FP32 NN计算层范围 VERIFIED；I03真实低比特文件验收及I05–I13尚未完成。不能将基础计算和资源测试等同完整推理支持。

完整子能力及候选技术见 [FEATURE_SCOPE.md](FEATURE_SCOPE.md)，按 F01–F08 分类并映射 I/R 任务。实现时依据具体能力 ID 更新本表和相应细节，不能把父任务完成自动等同其所有扩展/候选能力已通过。

## 已验证基础能力（独立 probe）

| 能力 | 状态 | 证据范围 |
|---|---|---|
| CUDA12.4 / GCC12 / CMake3.31.10 SM70 configure | PROBE | 原配置已通过；I01后续已完成foundation实际链接和回归，完整模型目标仍待实现 |
| fmt 12.1.0 / nvcc C++20 | PROBE | 原独立8种格式通过；后续 I01.2 已接入、17个源文件/调用方编译及10项格式断言通过（见实施记录） |
| Volta WMMA | PROBE | 全 256 个结果正确，SASS 含 HMMA.884 |
| cuBLAS / cuBLASLt FP16→FP32 | PROBE | 真实 H3 矩阵维度、合成输入、抽样数值及 GEMM 吞吐 |
| Volta dense attention references | PROBE | 三个独立编译后端、实际生产shape、外部FA GQA/causal/FP32 LSE；[R11V](benchmarks/2026-12-05-R11V-attention.md)，非生产实现 |
| VMM | PROBE | 6/6 设备本卡映射/读写/释放 |
| GPU P2P 能力 | PROBE | 30/30 有向组合 capability=1；未测传输 |
| Ulysses / Ring | PROBE | CPU 合成布局与 LSE 数学，未执行真实 NCCL |
| Ref2VA / Hybrid / Qwen INT8 checkpoint | PROBE | 结构/元数据检查通过；Ref2VA 主DiT INT8投影另在I02.6生产计算路径实测通过；完整加载和生成未验 |

## 后续每个特性的记录格式

特性 ID、名称、当前状态、实际实现范围、受影响路径、配置/默认行为、数据和硬件限制、测试证据与可重放命令、性能报告、已知问题、未验收项目。重要限制保留在本表；较大实现可另建 `features/<ID>-<name>.md`，并在此建立索引。不要删除失败历史或将测试不足误标为已支持。
