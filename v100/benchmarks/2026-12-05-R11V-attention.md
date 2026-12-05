# R11V — Independent Volta attention reference validation

2026-12-05. AC922 GPU0 V100-SXM2-16GB, CUDA12.4.131/GCC12.2, parent 790edaf. Reference source checkouts unchanged. GGML c9b151b8282073469dd1d73b904335f374eca805 (vendor CUTLASS SM70 BSD-3-Clause, FlashInfer SM70 Apache-2.0); external V100-SM_70-Flash-Attn-2-v1 7df63f63ebf5ef59dadd1924bf3ae224e45010f4, bundled CUTLASS e6233cbac5d7c7a865c19c91cd684ceece19513c. External kernel headers retain original license notices; no external source copied to Tela. Independent probe links directly against the two GGML wrapper translation units and compiles the external FA kernel header without Torch; local error callback definitions abort on failure. No runtime install or model modification.

## Reproduction

From workspace root (existing pinned references above):

```sh
mkdir -p tela-v100/build-r11v
numactl --membind=0,8 /usr/local/cuda-12.4/bin/nvcc -std=c++17 -O3 -arch=sm_70 --expt-relaxed-constexpr --extended-lambda -use_fast_math -DNDEBUG -Istable-diffusion/ggml/src -Istable-diffusion/ggml/include -Istable-diffusion/ggml/src/ggml-cuda/vendors/cutlass/include -Istable-diffusion/ggml/src/ggml-cuda/vendors/cutlass/examples/41_fused_multi_head_attention -Istable-diffusion/ggml/src/ggml-cuda/vendors/cutlass-sm70-attention -Istable-diffusion/ggml/src/ggml-cuda/vendors/flashinfer-sm70-attention -Xptxas=-v tela-v100/v100/benchmarks/probes/r11v_attention.cu stable-diffusion/ggml/src/ggml-cuda/vendors/cutlass-sm70-attention/ggml-cutlass-sm70-attention.cu stable-diffusion/ggml/src/ggml-cuda/vendors/flashinfer-sm70-attention/ggml-flashinfer-sm70-attention.cu -o tela-v100/build-r11v/ggml_attn
numactl --membind=0,8 tela-v100/build-r11v/ggml_attn
numactl --membind=0,8 /usr/local/cuda-12.4/bin/nvcc -std=c++17 -O3 -arch=sm_70 --expt-relaxed-constexpr --extended-lambda -use_fast_math -DNDEBUG -DR11_FA -Ireferences/V100-SM_70-Flash-Attn-2-v1/fa2_src/cutlass/include -Ireferences/V100-SM_70-Flash-Attn-2-v1/fa2_src/fmha_kernel -Xptxas=-v tela-v100/v100/benchmarks/probes/r11v_attention.cu -o tela-v100/build-r11v/fa_attn
numactl --membind=0,8 tela-v100/build-r11v/fa_attn
```

All exit0. Deterministic identical synthetic FP16 BHSD Q/K/V across backends where shapes match, float scale 1/sqrt(D), FP16 O, independent sampled FP64 stable softmax reference from the actual rounded inputs. Two warmups/3 CUDA-event repeats mean; excludes transfers/allocations, includes wrapper launches. Six sampled head/query combinations, every D output component (D128=768). No clock locks; no speedup claims about different workload shapes.

| Backend | Sq | Sk | H / KV | D | Causal | ms | Rel L2 | Max abs LSE |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| GGML CUTLASS64×128 |67|131|3/3|128|no|0.0242|0.000233973131|N/A|
| GGML CUTLASS |193|193|3/3|128|no|0.0256|0.000230873929|N/A|
| GGML CUTLASS |4096|4096|56/56|128|no|8.8347|0.000205543994|N/A|
| GGML CUTLASS |16384|16384|14/14|128|no|34.7525|0.000197511194|N/A|
| GGML FlashInfer |193|193|3/3|128|no|0.0754|0.000229066704|N/A|
| GGML FlashInfer |4096|4096|56/56|128|no|10.9063|0.000205958912|N/A|
| GGML FlashInfer |16384|16384|14/14|128|no|41.4979|0.000197521202|N/A|
| FA CUTLASS |67|131|4/2|128|no|0.0222|0.000239351273|9.61489552e-7|
| FA CUTLASS |67|131|4/2|128|yes|0.0212|0.000242278877|5.35829279e-7|
| FA CUTLASS |63|95|4/2|64|yes|0.0198|0.000240189367|4.52859663e-7|
| FA CUTLASS |63|95|4/2|72|no|0.0140|0.000267378552|6.13724685e-7|
| FA CUTLASS |4096|4096|56/56|128|no|12.1917|0.000205543994|1.012132e-6|
| FA CUTLASS |16384|16384|14/14|128|no|49.3466|0.000197511194|1.23404472e-6|

All 13 pass rel<.003, external FA LSE max abs<.002. GGML printed lse_err=0 is placeholder in the probe (no LSE returned), not measured LSE. 4096×56 and 16384×14 represent actual H3 head count and SP-like local head shape, not actual multi-GPU execution. ptxas: four GGML CUTLASS kernels zero spills, FlashInfer 4 B spill store/load, FA 32×128 D128 72/60 B and 64×64 D64 56/44 B spill stores/loads; actual SM70. No full external library linkage or modern GPU runs.

## Capability decision

| Backend | Tested capability | Not available/verified |
|---|---|---|
| GGML CUTLASS | unequal length, D128 noncausal, head-major strides | wrapper lacks external mask/LSE, half O, no GQA contract |
| GGML FlashInfer | equal length D128 noncausal | no mask/LSE or unequal lengths, half O |
| External FA CUTLASS | D64/72/128, GQA, rectangular, bottom-right causal, natural-log FP32 LSE | arbitrary H3 mask/Spark/reuse, all-masked/empty split, prefix/varlen not tested here; spills, half O |

No full QK score allocation in these kernels. Select independent native WMMA online-softmax FP32 accumulator/O/LSE for initial production implementation, avoiding incompatible CUTLASS versions and Torch or GGML runtime dependencies. Compare production speed with these reference measurements; no claim it will match tuned kernels. I04.3 owns explicit all-masked/empty partition, causal offset and segment/prefix handling. I04.4 owns safe QK norm/rotation/V range; I10 Ring merging and R16 Spark remain separate. R11V research/measurement complete, not inference support.
