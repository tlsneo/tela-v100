# V100 development changelog

按日期追加，每个完成或部分完成的任务独立记录，关联 ROADMAP ID、FEATURES 状态、测试及 benchmarks 报告。实际 Git 提交以 git log 为准；不要杜撰哈希。保留失败和未运行项。

## 2026-12-05 — Development documentation baseline

- 建立正式 V100 开发档案，明确本机 research/ 不纳入版本控制；后续以 v100/ 为实施计划、特性和性能记录的唯一正式入口。
- 迁入 21 项剩余任务、I01 实施拆分、平台及权重兼容性结论、独立 GPU/CPU 基线。保留可重放探针而非依赖 ignored research/。
- 独立前期证据：43 个非 Blackwell CUDA 单元均尝试编译；27 个对象、16 个失败；FP16/FP32 GEMM、WMMA、六卡本卡 VMM、fmt 探针通过。详见 benchmarks/2026-12-05-sm70-baseline.md。
- 未开始生产 SM70 后端；未完成完整链接、真实模型推理、多卡 NCCL 性能与现代 GPU 回归。
- 下一步 I01.1–I01.2。目录整理不计作 I01 生产实现完成。

## 2026-12-05 — Detailed feature scope

- 增加 FEATURE_SCOPE.md，将开发目标细化为八大模块的可追踪能力，并关联既有 I/R 任务和验收条件；明确核心、扩展与候选技术的区别。
- ROADMAP 补充 M1–M7 交付里程碑；更新 README/FEATURES 索引。仍为21项一级剩余任务，未新增生产实现，也未将任何生产能力标记为 VERIFIED。
- 本次为开发前文档范围核对，不运行 GPU 测试，不改 native/ 或本地 research/。

## 2026-12-05 — I01.1: SM70 development build preset

- 从开发档案基准 3ba7fb28475c7fd0cffa379eb7f02658f9c5fc1c 创建 feature/ac922-sm70 分支；main 未改动。
- native/CMakePresets.json 新增 sm70 configure/build preset，继承现有 dev 的 Ninja/Release/tests 约定，独立 native/build/sm70，架构仅70；原有 presets 不变。
- 实际配置（仓库根目录）：
  ```sh
  cmake -S native --preset sm70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++
  ```
  本机使用既有 CMake3.31.10 和 numactl --membind=0,8；Ninja1.11.1，GCC12.2，nvcc12.4.131；配置/生成 exit0，Release/SM70/H3_TESTS=ON。没有安装依赖、修改旧build目录或运行GPU。
- 仅完成配置子任务，不声称能完整构建或运行。I01.2–I01.6 与21项一级任务仍待完成；下一步 I01.2。

## 2026-12-05 — I01.2: host format compatibility

- 实现 h3::format 及 CMake CXX/CUDA 编译能力检测；固定 vendored fmt12.1.0（含许可与上游commit），不依赖外部PyTorch或安装系统包。迁移17个文件/调用方，保持格式字符串和缓存key；增加Core格式测试。
- 实测选定32个构建步骤成功；三个原 <format> 阻塞 CUDA 单元均编译通过，h3_core 和 h3_fmt 链接为静态库；修复GCC12字符串拼接警告，重新编译通过。Core CPU 4 passed / 1 skipped（缺上游固定checkpoint）；perf-lint 0违规。详见 [I01.2 实施记录](features/I01.2-format.md)。
- 未执行GPU推理、现代工具链 std::format 实际分支或完整引擎链接。没有性能变更声明。I01.1/I01.2 完成；剩余 I01.3–I01.6 与21项一级任务，下一步 I01.3。

## 2026-12-05 — I01.3: isolate SM70 foundation and guard inference dispatch

- 增加 unsupported capability 分类，现有 linear/attention 路径拒绝 pre-SM80；engine 提前检查、doctor 仍可诊断。新增真实 production profile 的 CPU 回归测试。
- SM70 preset 仅构建当前可用 foundation，隔离全部未实现的推理目标；不链接假实现。全新构建36步、四静态库/十测试可执行程序成功。CPU 5通过/2缺fixture跳过，实际 V100 gpu_read 通过，perf-lint 0违规。混合架构预期拒绝；SM86 配置及相关三个 host 对象通过。
- 现代 GPU 完整回归、真实计算后端、Heap/NUMA 仍未验；既有 layout.cpp GCC12 警告保留后续处理。见 [I01.3 实施记录](features/I01.3-foundation.md)。I01.4–I01.6 及21项一级任务仍待完成，下一步 I01.4。

## 2026-12-05 — I01.4: link and validate production DenseGemm

- 在 SM70 foundation 接入原有 blas.cpp/h3_kernels、cuBLASLt，不引入新的 GEMM 算法或假实现；新增 L0 测试覆盖真实 H3 矩阵维度、FP16输入/FP32输出、stride、alpha/beta 和宽数值范围。
- 干净构建40步、5静态库/11测试目标成功，CPU 5通过/2缺fixture跳过，gpu_read 与 kernels_dense_gemm 通过，SM86 测试对象编译成功，perf-lint 0违规。两轮生产 GEMM 测试的全部抽样误差为0；FP32范围131072正确，实测详见 [报告](benchmarks/2026-12-05-I01.4-dense-gemm.md)。
- 首次系统CMake过旧的配置错误已通过既有3.31.10工具解决。仍保留既有layout警告；未测完整模型、真实量化权重、NCCL或现代GPU运行。I01.5–I01.6 与21项一级任务仍待完成；下一步 I01.5。

## 2026-12-05 — I01.5: CPU NUMA budget and device ownership

- POWER Linux CPU DRAM预算排除无CPU HBM节点、尊重allowed/bind/interleave；动态保守free，环境覆盖不能抬高预算。Heap/Arena/Stream/Event显式归属，错误device/stream拒绝，owner释放和空Heap重绑；检查分配溢出。
- core_os 4次通过（default、双CPU节点、各单节点），core_heap扩展六卡2次通过；最终每卡free前后完全一致，pin计数复原；原pin/restore测试保留，perf-lint 0违规。[实施](features/I01.5-memory-ownership.md)、[实测](benchmarks/2026-12-05-I01.5-memory.md)。
- 先前core_io冷缓存前提失败由I01.6解决。没有全局NUMA策略修改、真实模型或NCCL执行。I01.6与21项一级任务仍待完成。

## 2026-12-05 — I01.6: foundation regression and close I01

- core_io fixture先flush/fsync再驱逐缓存，保留冷/热、parity、worker异常及pageable fallback断言；修复layout.cpp既有GCC12字符串警告，按编译能力选择warning选项。
- 新SM70构建40/40、5静态库/11测试，9通过/2缺fixture跳过/0失败，4个GPU L0均通过，零编译警告/错误匹配。core_io冷/热12切片各74613074字节逐字节一致，Pinned上传和低RAM回退通过；SM86相关28步/4CPU通过。perf-lint 0违规。[验收](features/I01.6-regression.md)、[实测](benchmarks/2026-12-05-I01.6-foundation-regression.md)。
- I01.1–I01.6 独立提交全部完成，M1达成；剩余20项一级任务。完整模型、现代GPU运行及两个上游fixture相关测试仍未验，未声称端到端生成或速度提升。下一步I02（真实W8A16/W16A16）。

## 2026-12-05 — I02.1: W16A16 FP32 production path

- 新增共享 A16 计算与 nn::Linear FP32 overload，保留原 BF16/现代后端；实际 V100 四组测试、两组H3生产shape通过，ptxas零spill，perf-lint 0违规。[实现](features/I02.1-w16a16.md)、[实测](benchmarks/2026-12-05-I02.1-w16a16.md)。
- I02.2–I02.6 及20项一级任务待完成；下一步I02.2。尚无真实权重/完整模型/现代GPU运行验收。

## 2026-12-05 — I02.2: plain INT8 A16

- INT8码值精确转half、FP32 dot后恢复每输出行scale、加bias；三组GPU实测与W16回归通过，ptxas零spill，perf-lint 0违规。[实现](features/I02.2-w8a16.md)、[实测](benchmarks/2026-12-05-I02.2-w8a16.md)。
- H256尚未启用，真实H3加载/执行不能使用普通INT8路径。I02.3–I02.6 待完成，下一步I02.3。

## 2026-12-05 — I02.3: H256 and wide-range activation

- 复用 Tela H256，FP32先缩放/旋转后一次转half；原 INT8 Weight 的FP32 forward接入。65536基向量单元逐项一致，NaN/Inf与invalid scale隔离、非法宽度及3组H256通过，原7组回归通过。ptxas 8入口零spill，perf-lint 0违规。[实现](features/I02.3-h256.md)、[实测](benchmarks/2026-12-05-I02.3-h256.md)。
- I02.4–I02.6仍待完成，20项一级任务；真实模型、LoRA、分块和GPU完整推理未验。

## 2026-12-05 — I02.4: FP32 residual, SwiGLU and LoRA

- A16 FP32 Linear/Mlp、分段gate与residual、原输入域两次A16低秩乘法；H256 rank4分支160输出及宽范围MLP 224输出逐项通过，原A16回归通过。ptxas 10入口零spill，perf-lint 0违规。[实现](features/I02.4-epilogue.md)、[实测](benchmarks/2026-12-05-I02.4-epilogue.md)。
- I02.5–I02.6及20项一级任务待完成；完整模型、真实LoRA文件、其他rank/激活与现代GPU运行尚未验。下一步I02.5。

## 2026-12-05 — I02.5: prepared weights and bounded token chunks

- 统一A16 prepare/run，显式arena快照保存half codes/scale/bias/exponents；Linear、MLP、LoRA跨分块复用，delta及中间激活按chunk分配。QKV M1025/256全部22041600输出一致；临时预算减少8271616 B，分块延迟增加，warm复用延迟实测。原始权重变更隔离、重新准备、错误stream拒绝、rank1/3/4及MLP尾块通过，ptxas零spill、perf-lint 0。[实现](features/I02.5-prepared-chunks.md)、[实测](benchmarks/2026-12-05-I02.5-prepared-chunks.md)。
- 快照由调用者持有和失效；不引入全局缓存、跨stream共享或全模型常驻half副本。I08/I11自动预算/预取/融合待实施；I02.6真实权重验收待完成。

## 2026-12-05 — I02.6: real Ref2VA checkpoint and I02 completion

- 新增真实checkpoint L1，按原loader dtype/shape/scale/H256合同只读验证50主Block、200投影，FP64原域抽样12800个输出，最大单投影相对L2 0.000571790846、最大抽样行0.000825714338；8组生产shape全部HMMA算法标志，warm/cold实测及显存预算。[实现及验收](features/I02.6-real-ref2va.md)、[报告](benchmarks/2026-12-05-I02.6-real-ref2va.md)、[逐投影CSV](benchmarks/2026-12-05-I02.6-real-ref2va.csv)。
- 全新SM70 53步，13测试通过/2缺fixture跳过/0失败；SM86相关9对象编译通过；ptxas 10入口零spill，perf-lint 0。I02六子任务完成，剩19项；M2待I03。合成activation+真实权重，不是完整Block或生成；HMMA为所执行Lt算法能力标志，不是硬件计数器。完整loader、实际LoRA文件、其他模型、现代运行及跨步缓存待对应任务。

## 2026-12-05 — I03.1: low-bit format contracts

- 实测350个Qwen packed INT4 H256 metadata/shape/scale，全scale有限正数；明确Comfy rowwise、Tela native Walsh groupwise与Qwen内部W4G32不可混用。NVFP4使用Tela本地E2M1/UE4M3合同；FP8软件解码不假设SM70 FP8硬件。[记录](features/I03.1-codec-contract.md)、[实测](benchmarks/2026-12-05-I03.1-codec-contract.md)。
- 未找到独立native INT4/NVFP4/FP8 checkpoint；后续真实验证须区分本机Qwen INT4原件与合成/真实权重派生测试。I03.2–I03.6待完成，19项一级任务。

## 2026-12-05 — I03.2: signed INT4 A16

- 同一A16权重准备/计算框架明确区分regular H256 rowwise和native Walsh group64/128/256；复用现有Walsh helper，不编译现代PTX，FP32 scale/half decode及FP32输出。六组实际V100通过，512个码值/全部256字节组合检查，两个生产shape实际Lt HMMA，I02三项回归通过，ptxas 21入口零spill、perf-lint 0。[实现](features/I03.2-int4-a16.md)、[实测](benchmarks/2026-12-05-I03.2-int4-a16.md)。
- 仅合成矩阵；初始重复码值测试存在消减导致抽样行相对误差超门限，改用全字节覆盖加异质码值，门限不变。native smooth/SVD和真实权重验收待I03.5/6。I03.3–I03.6剩余。

## 2026-12-05 — I03.3: native NVFP4 A16

- 复用Tela E2M1/UE4M3解码、runtime packed K64/N4尺度及H16；全局FP32 s2保留到输出恢复，decoded half快照不含s2。2032有效码值组合精确，非法scale隔离，K16/K528与N33/129尾部，生产QKV通过，旧INT4回归；ptxas 25入口零spill。[实现](features/I03.3-nvfp4-a16.md)、[实测](benchmarks/2026-12-05-I03.3-nvfp4-a16.md)。
- 仅本机native布局合成测试，外部swizzled/GGML不兼容；独立NVFP4 checkpoint未找到，SVD/smooth待I03.5，真实权重验收待I03.6；R10V专用HMMA/TurboMind候选不关闭。

## 2026-12-05 — I03.4: FP8 software decode A16

- 明确E4M3FN/E5M2编码，复用A16 half snapshot/FP32恢复，可选每输出行FP32 scale。全512编码、502有限码的8032输出精确，10非有限码按既有NaN合同隔离；H3 QKV/out生产shape HMMA，全部先前低比特测试通过。[实现](features/I03.4-fp8-a16.md)、[实测](benchmarks/2026-12-05-I03.4-fp8-a16.md)。
- 低层A16显式dtype接口，未新增现代Format/CLI或完整FP8 loader，不隐式支持MXFP8；真实FP8 checkpoint未找到。I03.5–I03.6剩余。

## 2026-12-05 — I03.5: Smooth Scale and native SVD A16

- 新增SM70 cold layout准备：INT4 scale转置、NVFP4 K64/N4 pack、BF16 D_eff fold；main仅对原输入除smooth及旋转，SVD/外部LoRA均消费原x。六组实机，rank0/32/64+外部rank3、gate/快照/分块，真实H3 shape合成权重，精确布局及fold通过；6 L0回归、30入口零spill、SM86 3对象、lint0。[实现](features/I03.5-svd-a16.md)、[实测](benchmarks/2026-12-05-I03.5-svd-a16.md)。
- 真实校准权重与完整loader尚未验；I03.6待完成，19项一级任务。

## 2026-12-05 — I03.6: real packed Qwen INT4 and available-data regression

- 350/350实际Qwen packed H256 W4投影、44800抽样输出通过FP64原域对照，最大layer相对L2 0.00060948516；14大矩阵HMMA、warm/cold实测。干净SM70 59步，16通过/2原fixture跳过/0失败，两个真实checkpoint L1及全部9 L0通过；SM86相关11对象检查（6重编）、30入口零spill、lint0。[验收](features/I03.6-real-qwen-int4.md)、[性能](benchmarks/2026-12-05-I03.6-qwen-int4.md)、[逐投影CSV](benchmarks/2026-12-05-I03.6-qwen-int4.csv)。
- I03计算实现完成，真实native INT4/SVDQuant、NVFP4、FP8 checkpoint缺失使I03.6完整验收仍BLOCKED；不将合成数据标为真实权重。M2部分验收，19项一级任务。推荐补对应文件或推进独立R11V/I04。未运行完整模型/真实生成/现代GPU。

## 2026-12-05 — R11V: independent Volta attention backends

- 本机原GGML CUTLASS、FlashInfer及独立FA CUTLASS头文件实际CUDA12.4/SM70编译运行，13组FP64对照通过；D128 4096×56头与16384×14头三方同条件实测，FA另验证不等长GQA、D64/D72、causal bottom-right及FP32 LSE。GGML wrapper无LSE/mask；FlashInfer与FA有spill，未采纳为生产依赖。[报告](benchmarks/2026-12-05-R11V-attention.md)。
- R11V完成，18项一级任务；I04.1–6待完成，选择自主native WMMA在线softmax基线，保留参考性能数据，不宣称Spark/完整推理已支持。

## 2026-12-05 — I04.1: native SM70 D128 dense attention

- 原生WMMA FP16 QKV、FP32 QK/PV/online softmax/O；SM70 fragment 768坐标全部验，warp内probability转换，Q常驻寄存器，共享Q/KV复用，64K tile、128Q tile，34,816B smem，零全score分配。四组实机通过，M4096 H56 16.1437ms、M16384 H14 60.5560ms，初版97.8838/386.9723ms；仍慢于R11V优化参考。210 registers零spill，SM86对象编译，lint0。[实现](features/I04.1-volta-dense.md)、[报告](benchmarks/2026-12-05-I04.1-volta-dense.md)。
- I04.2–6待完成，18项一级任务，生产仅D128无mask等头；完整模型未支持。

## 2026-12-05 — I04.2: D64/D72 and GQA

- 同一Volta kernel增加D64、内部D80逻辑D72及GQA头映射；独立Q/K/V/O stride、非对齐scalar加载、尾维0填充、padding输出隔离。10组实机，Qwen64Q/8KV D128与视觉16头D72生产shape，宽幅Q/K/V及小矩阵逐元素FP64通过，3入口零spill。[实现](features/I04.2-gqa-strides.md)、[实测](benchmarks/2026-12-05-I04.2-gqa-strides.md)。
- I04.3–6待完成，18项一级任务；不代表完整Qwen/VAE或真实模型激活已验。

## 2026-12-05 — I04.3: valid lengths, causal/segment/prefix masks and LSE

- 全局位置及行区间、可选共享prefix、独立有效长度；FP32自然对数LSE、空key/全mask零输出和负无穷LSE，因果CTA裁剪。18组GPU数值测试通过；双分片LSE合并相对L2 7.37e-5；6个SM70入口零spill，SM86编译、perf-lint通过。[实现](features/I04.3-mask-lse.md)、[实测](benchmarks/2026-12-05-I04.3-mask-lse.md)。
- I04.4–6待完成，18项一级任务。分片合并仅单GPU两次kernel及CPU合并验证，非NCCL/Ring实测；完整模型未支持。

## 2026-12-05 — I04.4: FP32 normalization and QKV preparation

- FP32 scaled RMS/centered norm、AdaNorm广播/区间，H3 QKV布局、BF16权重与48对split-half RoPE矩阵、FP16 Q/K/V及每KV head动态V缩放与FP32 O恢复。9组实机与3个实际Attention恢复路径，Norm相对L2最大6.94e-8；生产4096×5376 Norm约0.4253ms、4096×56×128 QKV prep约1.2080ms。8个CUDA入口零spill，SM86编译及perf-lint通过。[实现](features/I04.4-norm-rope.md)、[实测](benchmarks/2026-12-05-I04.4-norm-rope.md)。
- I04.5–6待完成，18项一级任务；真实checkpoint集成与完整模型尚未验收。

## 2026-12-05 — I04.5: FP32 NN integration

- 新增nn::NormF32/AttentionF32，组合A16 QKV、Q/K RMS/RoPE、native dense attention、V恢复、out投影、分段gate/residual与现有FP32 SwiGLU MLP；Ctx measure/replay一致，拒绝未支持的sparse/reuse plan。独立有效长度隔离Q/K/V padding及V peak。3组V100实测，合成H3 4096×5376、H56/D128、FF14336为65.4694ms，相对L2 1.58e-6（3行全部列）；6个更新CUDA入口零spill，SM86 3对象、lint0。[实现](features/I04.5-nn-f32.md)、[实测](benchmarks/2026-12-05-I04.5-nn-f32.md)。
- I04.6真实权重与最终回归待完成；18项一级任务。不是实际模型Block或完整推理。

## 2026-12-05 — I04.6: real Ref2VA INT8 dense NN and final regression

- 新增L1真实权重验收：第0/49层3-token完整独立FP64参考、第0层4096-token抽样独立QKV及下游计算。真实QKV/out/FC1/FC2与四个Norm权重，原epsilon，合成激活/调制/RoPE；生产22020096输出全有限且重放逐位一致；两阶段Gate FMA精确，QKV/Attention/MLP投影误差最大0.00051131839。4096-token单V100 67.1683ms，复测65.2752ms，operand+scratch 1.384GiB；非整模型显存/时延。[最终验收](features/I04.6-real-ref2va.md)、[性能及失败诊断](benchmarks/2026-12-05-I04.6-real-ref2va.md)。
- 干净SM70构建72步、最终20通过/2原fixture缺失跳过/0失败，12个L0及3个L1全部通过；200个Ref2VA和350个Qwen实际投影回归；14个I04 kernel入口零spill，6个SM86相关对象编译、lint0。保留真实权重测试中残差抵消及LSE/logit误差诊断；无现代GPU实机运行。
- I04六子任务全部完成，17项一级任务。I03真实native INT4/SVDQuant/NVFP4/FP8权重验收仍阻塞。推荐I05实际H3 Block、时步/模态条件、loader及逐层对照；未验整模型推理、多GPU或生成质量。
