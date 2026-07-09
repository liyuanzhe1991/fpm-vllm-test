# GLM-5.2 / MiniMax-M3 B200 FPM campaign report

Generated: `2026-07-07T04:36:19.513257+00:00`  
Campaign status: `measurement_or_analysis_in_progress`

## Executive result

The reusable campaign implementation covers static design, model inventory, runtime/backend contracts, guarded cluster lifecycle, immutable evidence capture, DP-rank aggregation, statistical interpolation, draft AIC export, and standalone reporting. 17 formal run(s) are available. Frozen confirmatory candidate passes: 1 (glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto); remaining topology/model gates are still open.

Infrastructure-only attempts do **not** count as model capability failures. A capability result requires a successful nonempty FPM aggregate and backend-marker checks. Every recorded attempt is paired with label-scoped cleanup evidence; the asset inventory separately verifies raw evidence is read-only.

| Candidate | Budget | Prefill MAPE % | Prefill Median % | Prefill P95 % | Decode MAPE % | Decode Median % | Decode P95 % | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | 96 | 4.243 | 3.265 | 11.668 | 4.450 | 2.838 | 12.332 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-partitioned/accuracy.json |

## Evidence boundary

- FPM latency means Dynamo scheduler `schedule` to `update_from_output` engine wall time, not kernel-only or request end-to-end time.
- Prefill uses real vLLM requests at `P=0`; decode uses deterministic synthetic external KV history.
- DEP `B` is local per attention-DP rank; exported `global_B = B × DP`. Topology latency is max rank wall-time per repeat, then the median of those maxima.
- Component timing cannot be inferred from FPM. Attention/MoE/communication backend claims require runtime log markers, successful forwards, and representative profiler evidence for kernel-boundary claims.
- Raw evidence and model-cache mounts are read-only. Model weights are referenced, never copied.

## Model inventory

| Model | Runtime architecture | Weights | Checkpoint bytes | Routed-expert bytes | Other tensor bytes | Max positions | Block | Shared path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM-5.2 FP8 | GlmMoeDsaForCausalLM | FP8 | 755,663,691,576 | 734,618,714,112 | 20,998,426,304 | 1048576 | 64 | /model-cache/glm-5.2-fp8 |
| GLM-5.2 NVFP4 | GlmMoeDsaForCausalLM | NVFP4 | 464,874,331,095 | 427,014,162,432 | 37,781,104,640 | 1048576 | 64 | /model-cache/models--nvidia--GLM-5.2-NVFP4 |

The observed MiniMax checkpoint differs from the current AIC local config: the runtime artifact is `MiniMaxM3SparseForConditionalGeneration` with a text context of 524288, so its dense legal set is 292 points rather than blindly reusing all 294 GLM coordinates.

The memory gate parses safetensors headers rather than treating DEP as full-checkpoint replication. Exact routed-expert bytes are divided by the pinned vLLM EP group (`TP×DP` for this campaign); non-routed bytes follow TP/PP partitioning. This cancels only deterministic lower-bound OOMs. Static passes still require real model-load and KV-capacity probes because allocator, kernels, temporary buffers, and TP/PP imbalance are not peak-modeled.

## Frozen sampling and validation

- Sampling freeze: `c598b8cf7c17c68bd2219dfac90fd42c666b50e5cdfb157e6ef74e7569125292`.
- Interpolation freeze: `2026-07-06T17:15:56Z` with status `frozen_before_validation_artifact_access` (`manifests/interpolation_method_freeze.json`).
- Sparse coordinate selection uses neither validation latency labels nor a model-specific latency surface. The aligned confirmatory Job deliberately measures the already-frozen sparse coordinates and validation coordinates together to remove cross-Job drift.
- The frozen primary budget is 96 points per model: 48 Prefill and 48 Decode, below the one-half dense-candidate cap.
- Primary selection is boundary/landmark anchors + Halton candidate generation + workload-space maximin.
- The frozen primary predictor is a 12-neighbor, target-centered local quadratic fit of log latency. Neighbor selection uses normalized `(log B, log L, log B×L)` workload distance, inverse-distance weights, and a fixed `0.001` ridge on non-intercept terms. It is a deterministic statistical interpolator, not an ML model.
- Comparisons retain workload log-latency IDW-4, raw-latency 2-D IDW-4, and regime-aware log IDW-4.

The collection runs the frozen comparison union once. Actual union sizes are below; the timing gate uses these manifest-derived counts and a capture-scaled conservative bound.

| Model | Selected budget | Unique union counts | Capture sizes |
| --- | --- | --- | --- |
| glm52_fp8 | 96 | {'decode': 48, 'prefill': 48, 'total': 96} | 18 |
| glm52_nvfp4 | 96 | {'decode': 48, 'prefill': 48, 'total': 96} | 18 |

| Model | Full legal | Static cancellations | Frozen audit |
| --- | --- | --- | --- |
| glm52_fp8 | {'decode': 184, 'prefill': 122, 'total': 306} | 0 | {'decode': 136, 'prefill': 74, 'total': 210} |
| glm52_nvfp4 | {'decode': 184, 'prefill': 122, 'total': 306} | 0 | {'decode': 136, 'prefill': 74, 'total': 210} |

| Candidate | Budget | Predictor | Frozen at UTC | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | unknown | workload_log_latency_local_quadratic12 | 2026-07-06T17:15:56Z | frozen_before_validation_artifact_access | manifests/interpolation_method_freeze.json |

No post-freeze runtime-capacity amendment was required.

## Backend contract from pinned runtime code

- GLM-5.2/SM100: sparse decode backend `FLASHINFER_MLA_SPARSE`, prefill backend `FLASH_ATTN MLA`, block size 64, and NVFP4 MoE backend marker `FLASHINFER_TRTLLM`.
- MiniMax-M3/SM100: native sparse prefill uses MSA for index scoring and sparse attention; decode intentionally uses Triton fused indexer + split-K attention. Block size is 128. Sparse attention is an eager break outside the surrounding CUDA graph.
- Source paths and SHA-256 values are frozen in `config/backend_contracts.json` against image `nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly@sha256:67c4e55999cfd1f79cb5b5d59fcc20def55e6f465f819f4dbdb69c08613a6b4c`.

## Validated experiment configuration and Backend evidence

Completed capability probes in the current evidence set: glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto, glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto, glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto. A matrix candidate absent from these tables has no completed backend evidence and must not inherit a backend result from another world size, model, or topology.

Precision fields are not interchangeable: `Weights` is checkpoint weight format, `KV cache` is cache storage format, `MoE compute` is the routed-expert backend format, and activation precision was not separately recorded by these artifacts. `TP/EP/DP/PP dispatch` is the ordered vLLM backend dispatch list observed in the probe log; it is not a claim that one entry handles every collective. `N/A` means the group was inactive in that topology, while `not observed` means evidence is missing.

### Experiment configuration

| Candidate | Model | Architecture | Mode | W | TP | PP | DP | EP | Nodes x GPU | Weights | KV cache | MoE compute | Activations | Block | CUDA graph | Configuration evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | zai-org/GLM-5.2-NVFP4 | GlmMoeDsaForCausalLM | PP | 4 | 2 | 2 | 1 | False | 1 x 4 | NVFP4 | fp8_e4m3 | NVFP4 | not_separately_recorded | 64 | FULL_AND_PIECEWISE, max=8192 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/probe/attempt-2/control/run-spec.json |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | zai-org/GLM-5.2-NVFP4 | GlmMoeDsaForCausalLM | TEP | 4 | 4 | 1 | 1 | True | 1 x 4 | NVFP4 | fp8_e4m3 | NVFP4 | not_separately_recorded | 64 | FULL_AND_PIECEWISE, max=8192 | runs/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/probe/attempt-1/control/run-spec.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | zai-org/GLM-5.2-NVFP4 | GlmMoeDsaForCausalLM | TP-only | 4 | 4 | 1 | 1 | False | 1 x 4 | NVFP4 | fp8_e4m3 | NVFP4 | not_separately_recorded | 64 | FULL_AND_PIECEWISE, max=8192 | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/probe/attempt-2/control/run-spec.json |

### Attention and MoE Backends

| Candidate | Prefill Attention BE | Decode Attention BE | MoE BE | Markers | FPM forwards | Status | Runtime-log evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | FLASH_ATTN (FA2) | FLASHINFER_MLA_SPARSE | FLASHINFER_TRTLLM (['NvFp4']) | 3/3 | 8 | passed | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/probe/attempt-2/raw/pod-logs/fpm-glm52-nvfp4-pp4-1af10e-probe-a2-20260706t184121z-0.log |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | FLASH_ATTN (FA2) | FLASHINFER_MLA_SPARSE | FLASHINFER_TRTLLM (['NvFp4']) | 5/5 | 8 | passed | runs/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/probe/attempt-1/raw/pod-logs/fpm-glm52-nvfp4-tep4-f05c88-probe-a1-20260706t173411-0.log |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | FLASH_ATTN (FA2) | FLASHINFER_MLA_SPARSE | FLASHINFER_TRTLLM (['NvFp4']) | 3/3 | 8 | passed | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/probe/attempt-2/raw/pod-logs/fpm-glm52-nvfp4-tp4-3ec7d4-probe-a2-20260706t164613z-0.log |

For GLM-5.2, `FLASH_ATTN_MLA (FA2)` means the runtime selected the FlashAttention MLA Prefill Backend and explicitly logged that FA4 was unsupported for `head_size=256`, so execution fell back to FA2.

### Communication Backends and validation level

| Candidate | TP dispatch | EP dispatch | DP dispatch | PP dispatch | Communication runtime | Validation level | Isolated BE microbench | Profiler boundary verified | Outcome | Capability evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | CUSTOM -> SYMM_MEM -> PYNCCL (ordered dispatch) | N/A (group inactive) | N/A (group inactive) | PYNCCL (ordered dispatch) | NCCL 2.28.9+cuda13.0 | integrated_FPM_forward_plus_resolved_config_plus_runtime_log_markers | False | False | passed_with_runtime_capacity_cancellations | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/probe/attempt-2/capability.json |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | CUSTOM -> SYMM_MEM -> PYNCCL (ordered dispatch) | PYNCCL (ordered dispatch) | N/A (group inactive) | N/A (group inactive) | NCCL 2.28.9+cuda13.0 | integrated_FPM_forward_plus_resolved_config_plus_runtime_log_markers | False | False | passed_with_runtime_capacity_cancellations | derived/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/probe/attempt-1/capability.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | CUSTOM -> SYMM_MEM -> PYNCCL (ordered dispatch) | N/A (group inactive) | N/A (group inactive) | N/A (group inactive) | NCCL 2.28.9+cuda13.0 | integrated_FPM_forward_plus_resolved_config_plus_runtime_log_markers | False | False | passed_with_runtime_capacity_cancellations | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/probe/attempt-2/capability.json |

`integrated_FPM_forward_plus_runtime_log_markers` means the complete model Forward ran and the Backend selection appeared in its runtime log. It does **not** mean that Attention, MoE, or communication was independently microbenchmarked, nor that an Nsight trace verified exact kernel boundaries.

## Candidate matrix

| Candidate | Mode | W | TP | PP | DP | EP | Residency GiB/GPU | Static status | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_prefill_flash_attn_fa2 | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_prefill_flashinfer | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_prefill_trtllm_ragged | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_prefill_tokenspeed_mla | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_decode_flashmla_sparse | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_moe_fp8_deep_gemm | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_moe_fp8_cutlass | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_moe_fp8_triton | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w4__tp4_pp1_dp1_ep0__be_tp_nccl_only | tp | 4 | 4 | 1 | 1 | False | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_prefill_flash_attn_fa2 | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_prefill_flashinfer | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_prefill_trtllm_ragged | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_prefill_tokenspeed_mla | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_decode_flashinfer_mla_sparse_explicit | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_decode_flashmla_sparse | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_moe_fp8_deep_gemm | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_moe_fp8_cutlass | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_moe_fp8_triton | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_tp_nccl_only | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_allgather_reducescatter | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_deepep_high_throughput | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_deepep_low_latency | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_deepep_v2 | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_flashinfer_nvlink_two_sided | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_flashinfer_nvlink_one_sided | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_nixl | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_naive_removed | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter, expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tep__w4__tp4_pp1_dp1_ep1__be_ep_pplx_removed | tep | 4 | 4 | 1 | 1 | True | 175.93 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent, expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_baseline_auto | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_prefill_flash_attn_fa2 | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_prefill_flashinfer | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_prefill_trtllm_ragged | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_prefill_tokenspeed_mla | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_decode_flashinfer_mla_sparse_explicit | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_decode_flashmla_sparse | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_moe_fp8_deep_gemm | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_moe_fp8_cutlass | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_moe_fp8_triton | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_allgather_reducescatter | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_deepep_high_throughput | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_deepep_low_latency | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_deepep_v2 | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_flashinfer_nvlink_two_sided | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_flashinfer_nvlink_one_sided | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_nixl | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_naive_removed | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter, expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__dep__w4__tp1_pp1_dp4_ep1__be_ep_pplx_removed | dep | 4 | 1 | 1 | 4 | True | 190.6 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent, expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_baseline_auto | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_prefill_flash_attn_fa2 | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_prefill_flashinfer | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_prefill_trtllm_ragged | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_prefill_tokenspeed_mla | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_decode_flashmla_sparse | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_moe_fp8_deep_gemm | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_moe_fp8_cutlass | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_moe_fp8_triton | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w8__tp8_pp1_dp1_ep0__be_tp_nccl_only | tp | 8 | 8 | 1 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_baseline_auto | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_prefill_flash_attn_fa2 | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_prefill_flashinfer | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_prefill_trtllm_ragged | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_prefill_tokenspeed_mla | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_decode_flashinfer_mla_sparse_explicit | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_decode_flashmla_sparse | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_moe_fp8_deep_gemm | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_moe_fp8_cutlass | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_moe_fp8_triton | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_tp_nccl_only | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_allgather_reducescatter | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_deepep_high_throughput | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_deepep_low_latency | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_deepep_v2 | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_flashinfer_nvlink_two_sided | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_flashinfer_nvlink_one_sided | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_nixl | tep | 8 | 8 | 1 | 1 | True | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_naive_removed | tep | 8 | 8 | 1 | 1 | True | 87.97 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_fp8__tep__w8__tp8_pp1_dp1_ep1__be_ep_pplx_removed | tep | 8 | 8 | 1 | 1 | True | 87.97 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_baseline_auto | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_prefill_flash_attn_fa2 | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_prefill_flashinfer | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_prefill_trtllm_ragged | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_prefill_tokenspeed_mla | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_decode_flashinfer_mla_sparse_explicit | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_decode_flashmla_sparse | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_moe_fp8_deep_gemm | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_moe_fp8_cutlass | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_moe_fp8_triton | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_allgather_reducescatter | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_deepep_high_throughput | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_deepep_low_latency | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_deepep_v2 | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_flashinfer_nvlink_two_sided | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_flashinfer_nvlink_one_sided | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_nixl | dep | 8 | 1 | 1 | 8 | True | 105.08 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_naive_removed | dep | 8 | 1 | 1 | 8 | True | 105.08 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_fp8__dep__w8__tp1_pp1_dp8_ep1__be_ep_pplx_removed | dep | 8 | 1 | 1 | 8 | True | 105.08 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_baseline_auto | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_prefill_flash_attn_fa2 | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_prefill_flashinfer | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_prefill_trtllm_ragged | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_prefill_tokenspeed_mla | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_decode_flashmla_sparse | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_moe_fp8_deep_gemm | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_moe_fp8_cutlass | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_moe_fp8_triton | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tp__w16__tp16_pp1_dp1_ep0__be_tp_nccl_only | tp | 16 | 16 | 1 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_baseline_auto | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_prefill_flash_attn_fa2 | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_prefill_flashinfer | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_prefill_trtllm_ragged | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_prefill_tokenspeed_mla | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_decode_flashinfer_mla_sparse_explicit | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_decode_flashmla_sparse | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_moe_fp8_deep_gemm | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_moe_fp8_cutlass | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_moe_fp8_triton | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_tp_nccl_only | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_allgather_reducescatter | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_deepep_high_throughput | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_deepep_low_latency | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_deepep_v2 | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_flashinfer_nvlink_two_sided | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_flashinfer_nvlink_one_sided | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_nixl | tep | 16 | 16 | 1 | 1 | True | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_naive_removed | tep | 16 | 16 | 1 | 1 | True | 43.98 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_fp8__tep__w16__tp16_pp1_dp1_ep1__be_ep_pplx_removed | tep | 16 | 16 | 1 | 1 | True | 43.98 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_baseline_auto | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_prefill_flash_attn_fa2 | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_prefill_flashinfer | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_prefill_trtllm_ragged | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_prefill_tokenspeed_mla | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_decode_flashinfer_mla_sparse_explicit | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_decode_flashmla_sparse | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_moe_fp8_deep_gemm | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_moe_fp8_cutlass | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_moe_fp8_triton | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_allgather_reducescatter | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_deepep_high_throughput | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_deepep_low_latency | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_deepep_v2 | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_flashinfer_nvlink_two_sided | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_flashinfer_nvlink_one_sided | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_nixl | dep | 16 | 1 | 1 | 16 | True | 62.32 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_naive_removed | dep | 16 | 1 | 1 | 16 | True | 62.32 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_fp8__dep__w16__tp1_pp1_dp16_ep1__be_ep_pplx_removed | dep | 16 | 1 | 1 | 16 | True | 62.32 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_prefill_flash_attn_fa2 | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_prefill_flashinfer | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_prefill_trtllm_ragged | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_prefill_tokenspeed_mla | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_decode_flashmla_sparse | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_moe_flashinfer_trtllm_explicit | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_moe_flashinfer_cutlass | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_moe_marlin | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_tp_nccl_only | tp | 4 | 4 | 1 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_prefill_flash_attn_fa2 | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_prefill_flashinfer | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_prefill_trtllm_ragged | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_prefill_tokenspeed_mla | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_decode_flashinfer_mla_sparse_explicit | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_decode_flashmla_sparse | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_moe_flashinfer_trtllm_explicit | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_moe_flashinfer_cutlass | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_moe_marlin | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_tp_nccl_only | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_allgather_reducescatter | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_deepep_high_throughput | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_deepep_low_latency | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_deepep_v2 | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_flashinfer_nvlink_two_sided | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_flashinfer_nvlink_one_sided | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_nixl | tep | 4 | 4 | 1 | 1 | True | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_naive_removed | tep | 4 | 4 | 1 | 1 | True | 108.22 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_ep_pplx_removed | tep | 4 | 4 | 1 | 1 | True | 108.22 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_baseline_auto | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_prefill_flash_attn_fa2 | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_prefill_flashinfer | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_prefill_trtllm_ragged | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_prefill_tokenspeed_mla | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_decode_flashinfer_mla_sparse_explicit | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_decode_flashmla_sparse | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_moe_flashinfer_trtllm_explicit | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_moe_flashinfer_cutlass | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_moe_marlin | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_allgather_reducescatter | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_deepep_high_throughput | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_deepep_low_latency | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_deepep_v2 | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_flashinfer_nvlink_two_sided | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_flashinfer_nvlink_one_sided | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_nixl | dep | 4 | 1 | 1 | 4 | True | 134.61 | eligible_for_runtime_preflight | tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_naive_removed | dep | 4 | 1 | 1 | 4 | True | 134.61 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_ep_pplx_removed | dep | 4 | 1 | 1 | 4 | True | 134.61 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_baseline_auto | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_prefill_flash_attn_fa2 | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_prefill_flashinfer | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_prefill_trtllm_ragged | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_prefill_tokenspeed_mla | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_decode_flashmla_sparse | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_moe_flashinfer_trtllm_explicit | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_moe_flashinfer_cutlass | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_moe_marlin | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_tp_nccl_only | tp | 8 | 8 | 1 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_baseline_auto | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_prefill_flash_attn_fa2 | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_prefill_flashinfer | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_prefill_trtllm_ragged | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_prefill_tokenspeed_mla | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_decode_flashinfer_mla_sparse_explicit | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_decode_flashmla_sparse | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_moe_flashinfer_trtllm_explicit | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_moe_flashinfer_cutlass | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_moe_marlin | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_tp_nccl_only | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_allgather_reducescatter | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_deepep_high_throughput | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_deepep_low_latency | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_deepep_v2 | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_flashinfer_nvlink_two_sided | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_flashinfer_nvlink_one_sided | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_nixl | tep | 8 | 8 | 1 | 1 | True | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_naive_removed | tep | 8 | 8 | 1 | 1 | True | 54.11 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_nvfp4__tep__w8__tp8_pp1_dp1_ep1__be_ep_pplx_removed | tep | 8 | 8 | 1 | 1 | True | 54.11 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_baseline_auto | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_prefill_flash_attn_fa2 | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_prefill_flashinfer | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_prefill_trtllm_ragged | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_prefill_tokenspeed_mla | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_decode_flashinfer_mla_sparse_explicit | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_decode_flashmla_sparse | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_moe_flashinfer_trtllm_explicit | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_moe_flashinfer_cutlass | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_moe_marlin | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_allgather_reducescatter | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_deepep_high_throughput | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_deepep_low_latency | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_deepep_v2 | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_flashinfer_nvlink_two_sided | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_flashinfer_nvlink_one_sided | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_nixl | dep | 8 | 1 | 1 | 8 | True | 84.9 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_naive_removed | dep | 8 | 1 | 1 | 8 | True | 84.9 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_nvfp4__dep__w8__tp1_pp1_dp8_ep1__be_ep_pplx_removed | dep | 8 | 1 | 1 | 8 | True | 84.9 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_baseline_auto | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_prefill_flash_attn_fa2 | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_prefill_flashinfer | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_prefill_trtllm_ragged | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_prefill_tokenspeed_mla | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_decode_flashmla_sparse | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_moe_flashinfer_trtllm_explicit | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_moe_flashinfer_cutlass | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_moe_marlin | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_tp_nccl_only | tp | 16 | 16 | 1 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_baseline_auto | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_prefill_flash_attn_fa2 | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_prefill_flashinfer | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_prefill_trtllm_ragged | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_prefill_tokenspeed_mla | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_decode_flashinfer_mla_sparse_explicit | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_decode_flashmla_sparse | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_moe_flashinfer_trtllm_explicit | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_moe_flashinfer_cutlass | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_moe_marlin | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_tp_nccl_only | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_allgather_reducescatter | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_deepep_high_throughput | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_deepep_low_latency | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_deepep_v2 | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_flashinfer_nvlink_two_sided | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_flashinfer_nvlink_one_sided | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_nixl | tep | 16 | 16 | 1 | 1 | True | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_naive_removed | tep | 16 | 16 | 1 | 1 | True | 27.05 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_nvfp4__tep__w16__tp16_pp1_dp1_ep1__be_ep_pplx_removed | tep | 16 | 16 | 1 | 1 | True | 27.05 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_baseline_auto | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_prefill_flash_attn_fa2 | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_prefill_flashinfer | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_prefill_trtllm_ragged | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_prefill_tokenspeed_mla | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_decode_flashinfer_mla_sparse_explicit | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_decode_flashmla_sparse | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_moe_flashinfer_trtllm_explicit | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_moe_flashinfer_cutlass | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_moe_marlin | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_allgather_reducescatter | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_deepep_high_throughput | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_deepep_low_latency | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_deepep_v2 | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_flashinfer_nvlink_two_sided | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_flashinfer_nvlink_one_sided | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_nixl | dep | 16 | 1 | 1 | 16 | True | 60.04 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_naive_removed | dep | 16 | 1 | 1 | 16 | True | 60.04 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites naive to allgather_reducescatter |
| glm52_nvfp4__dep__w16__tp1_pp1_dp16_ep1__be_ep_pplx_removed | dep | 16 | 1 | 1 | 16 | True | 60.04 | blocked | backend_variant_blocked_silent_fallback:vLLM 0.24.0 rewrites pplx to allgather_reducescatter and pplx_kernels is absent |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_baseline_auto | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_prefill_flash_attn_fa2 | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_prefill_flashinfer | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_prefill_trtllm_ragged | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_prefill_tokenspeed_mla | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_decode_flashmla_sparse | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_moe_fp8_deep_gemm | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_moe_fp8_cutlass | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_moe_fp8_triton | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w8__tp4_pp2_dp1_ep0__be_tp_nccl_only | pp | 8 | 4 | 2 | 1 | False | 87.97 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_baseline_auto | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_prefill_flash_attn_fa2 | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_prefill_flashinfer | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_prefill_trtllm_ragged | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_prefill_tokenspeed_mla | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_decode_flashmla_sparse | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_moe_fp8_deep_gemm | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_moe_fp8_cutlass | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_moe_fp8_triton | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_fp8__pp__w16__tp8_pp2_dp1_ep0__be_tp_nccl_only | pp | 16 | 8 | 2 | 1 | False | 43.98 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_prefill_flash_attn_fa2 | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_prefill_flashinfer | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_prefill_trtllm_ragged | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_prefill_tokenspeed_mla | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_decode_flashmla_sparse | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_moe_flashinfer_trtllm_explicit | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_moe_flashinfer_cutlass | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_moe_marlin | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_tp_nccl_only | pp | 4 | 2 | 2 | 1 | False | 108.22 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_baseline_auto | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_prefill_flash_attn_fa2 | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_prefill_flashinfer | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_prefill_trtllm_ragged | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_prefill_tokenspeed_mla | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_decode_flashmla_sparse | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_moe_flashinfer_trtllm_explicit | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_moe_flashinfer_cutlass | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_moe_marlin | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w8__tp4_pp2_dp1_ep0__be_tp_nccl_only | pp | 8 | 4 | 2 | 1 | False | 54.11 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_baseline_auto | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_prefill_flash_attn_fa2 | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_prefill_flashinfer | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_prefill_trtllm_ragged | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_prefill_tokenspeed_mla | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_decode_flashinfer_mla_sparse_explicit | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_decode_flashmla_sparse | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_moe_flashinfer_trtllm_explicit | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_moe_flashinfer_cutlass | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_moe_marlin | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |
| glm52_nvfp4__pp__w16__tp8_pp2_dp1_ep0__be_tp_nccl_only | pp | 16 | 8 | 2 | 1 | False | 27.05 | eligible_for_runtime_preflight | runtime gates pending |

## Attempts and cleanup

| Attempt | Run ID | Status | Pod/GPU | Classification | Evidence |
| --- | --- | --- | --- | --- | --- |
| attempt-1 | fpm-glm52-nvfp4-dep4-74c996-probe-a1-20260706t180843 | failed | Pod=Running, container_started=True | deterministic_capacity_failure | runs/glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_baseline_auto/probe/attempt-1/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-dep4-7f97f5-probe-a1-20260706t181617 | failed | Pod=Running, container_started=True | deterministic_capacity_failure | runs/glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_moe_flashinfer_cutlass/probe/attempt-1/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-dep4-d5a77a-probe-a1-20260706t182248 | failed | Pod=Running, container_started=True | deterministic_capacity_failure | runs/glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_moe_marlin/probe/attempt-1/failure-classification-v2.json |
| attempt-6 | fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a6-202 | blocked | 0 GPU Pods | cluster_capacity_preflight_blocked | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-6/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-pp4-1af10e-audit-a1-20260706t190424z | failed | Pod=Running, container_started=True | deterministic_capacity_failure | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/audit/attempt-1/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-pp4-1af10e-probe-a1-20260706t183025z | failed | Pod=Running, container_started=True | deterministic_capacity_failure | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/probe/attempt-1/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-tep4-f05c88-audit-a1-20260706t175155 | failed | Pod=Running, container_started=True | infrastructure_or_runtime_failure | runs/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/audit/attempt-1/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-tp16-08cc05-probe-a1-20260707t000523 | blocked | 0 GPU Pods | cluster_capacity_preflight_blocked | runs/glm52_nvfp4__tp__w16__tp16_pp1_dp1_ep0__be_baseline_auto/probe/attempt-1/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-tp4-3ec7d4-probe-a1-20260706t163753z | failed | Pod=Running, container_started=True | deterministic_capacity_failure | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/probe/attempt-1/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-tp8-cfb8ca-probe-a1-20260706t173332z | blocked | 0 GPU Pods | cluster_capacity_preflight_blocked | runs/glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_baseline_auto/probe/attempt-1/failure-classification-v2.json |
| attempt-2 | fpm-glm52-nvfp4-tp8-cfb8ca-probe-a2-20260707t000430z | blocked | 0 GPU Pods | cluster_capacity_preflight_blocked | runs/glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_baseline_auto/probe/attempt-2/failure-classification-v2.json |
| attempt-1 | fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a1-202 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-1/raw/extraction-verdict.json |
| attempt-2 | fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a2-202 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-2/raw/extraction-verdict.json |
| attempt-3 | fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a3-202 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-3/raw/extraction-verdict.json |
| attempt-4 | fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a4-202 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-4/raw/extraction-verdict.json |
| attempt-5 | fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a5-202 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-5/raw/extraction-verdict.json |
| attempt-7 | fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a7-202 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-7/raw/extraction-verdict.json |
| attempt-8 | fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a8-202 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-8/raw/extraction-verdict.json |
| attempt-2 | fpm-glm52-nvfp4-pp4-1af10e-probe-a2-20260706t184121z | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/probe/attempt-2/raw/extraction-verdict.json |
| attempt-1 | fpm-glm52-nvfp4-pp4-1af10e-sparse-a1-20260706t185110 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/sparse/attempt-1/raw/extraction-verdict.json |
| attempt-1 | fpm-glm52-nvfp4-tep4-f05c88-audit-a1-20260706t175155 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/audit/attempt-1/raw/extraction-verdict.json |
| attempt-1 | fpm-glm52-nvfp4-tep4-f05c88-probe-a1-20260706t173411 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/probe/attempt-1/raw/extraction-verdict.json |
| attempt-1 | fpm-glm52-nvfp4-tep4-f05c88-sparse-a1-20260706t17413 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/sparse/attempt-1/raw/extraction-verdict.json |
| attempt-1 | fpm-glm52-nvfp4-tp4-3ec7d4-audit-a1-20260706t170905z | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/audit/attempt-1/raw/extraction-verdict.json |
| attempt-1 | fpm-glm52-nvfp4-tp4-3ec7d4-cv-rerun-a1-20260706t1725 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/cv_rerun/attempt-1/raw/extraction-verdict.json |
| attempt-2 | fpm-glm52-nvfp4-tp4-3ec7d4-probe-a2-20260706t164613z | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/probe/attempt-2/raw/extraction-verdict.json |
| attempt-1 | fpm-glm52-nvfp4-tp4-3ec7d4-sparse-a1-20260706t165825 | passed | benchmarks=1 | formal_measurement | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/sparse/attempt-1/raw/extraction-verdict.json |

## Formal aggregate inventory

| Run ID | Candidate | Stage | Points | Cancelled | High-CV | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a1-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 1 | 0 | 0 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-1/aggregate.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a2-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 32 | 0 | 0 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-2/aggregate.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a3-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 32 | 0 | 0 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-3/aggregate.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a4-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 10 | 0 | 0 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-4/aggregate.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a5-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 103 | 0 | 1 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-5/aggregate.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a7-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 177 | 0 | 14 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-7/aggregate.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a8-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 177 | 0 | 13 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-8/aggregate.json |
| partitioned:1a231f234ce813d1 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | partitioned_validation | 177 | 0 | 1 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/audit-partitioned/attempt-1/aggregate.json |
| fpm-glm52-nvfp4-pp4-1af10e-probe-a2-20260706t184121z | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | probe | 8 | 2 | 0 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/probe/attempt-2/aggregate.json |
| fpm-glm52-nvfp4-pp4-1af10e-sparse-a1-20260706t185110 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | sparse | 96 | 0 | 2 | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/sparse/attempt-1/aggregate.json |
| fpm-glm52-nvfp4-tep4-f05c88-audit-a1-20260706t175155 | glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | audit | 168 | 0 | 3 | derived/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/audit/attempt-1/aggregate.json |
| fpm-glm52-nvfp4-tep4-f05c88-probe-a1-20260706t173411 | glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | probe | 8 | 2 | 0 | derived/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/probe/attempt-1/aggregate.json |
| fpm-glm52-nvfp4-tep4-f05c88-sparse-a1-20260706t17413 | glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | sparse | 96 | 0 | 8 | derived/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/sparse/attempt-1/aggregate.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-audit-a1-20260706t170905z | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | audit | 174 | 0 | 4 | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/audit/attempt-1/aggregate-cv-merged.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-audit-a1-20260706t170905z | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | audit | 174 | 0 | 4 | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/audit/attempt-1/aggregate.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-cv-rerun-a1-20260706t1725 | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | cv_rerun | 13 | 0 | 0 | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/cv_rerun/attempt-1/aggregate.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-cv-rerun-a1-20260706t1725 | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | cv_rerun_subset | 4 | 0 | 0 | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/cv_rerun/attempt-1/subsets/audit.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-cv-rerun-a1-20260706t1725 | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | cv_rerun_subset | 9 | 0 | 0 | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/cv_rerun/attempt-1/subsets/sparse.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-probe-a2-20260706t164613z | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | probe | 8 | 2 | 0 | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/probe/attempt-2/aggregate.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-sparse-a1-20260706t165825 | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | sparse | 96 | 0 | 9 | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/sparse/attempt-1/aggregate-cv-merged.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-sparse-a1-20260706t165825 | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | sparse | 96 | 0 | 9 | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/sparse/attempt-1/aggregate.json |

## Resource wall-clock

Total successful collection wall-clock: **8047.926 s across 15 successful formal run(s)**. This is the sum of each LWS creation-to-last-result-writer-success duration; it is not GPU kernel time. A full-sweep-only total is `unknown`.

| Run ID | Candidate | Stage | Seconds | Started | Finished | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a1-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 479.201 | 2026-07-07T00:31:13Z | 2026-07-07T00:39:12.201451+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-1/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a2-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 463.515 | 2026-07-07T00:42:39Z | 2026-07-07T00:50:22.514506+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-2/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a3-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 639.225 | 2026-07-07T00:52:26Z | 2026-07-07T01:03:05.225162+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-3/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a4-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 448.900 | 2026-07-07T01:07:14Z | 2026-07-07T01:14:42.899824+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-4/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a5-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 344.923 | 2026-07-07T01:18:37Z | 2026-07-07T01:24:21.922642+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-5/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a7-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 929.335 | 2026-07-07T03:48:29Z | 2026-07-07T04:03:58.334721+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-7/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-pp4-1af10e-aligned-validation-a8-202 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | 959.047 | 2026-07-07T04:08:50Z | 2026-07-07T04:24:49.046769+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-8/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-pp4-1af10e-probe-a2-20260706t184121z | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | probe | 398.647 | 2026-07-06T18:42:49Z | 2026-07-06T18:49:27.646864+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/probe/attempt-2/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-pp4-1af10e-sparse-a1-20260706t185110 | glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | sparse | 596.083 | 2026-07-06T18:52:37Z | 2026-07-06T19:02:33.082651+00:00 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/sparse/attempt-1/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-tep4-f05c88-probe-a1-20260706t173411 | glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | probe | 344.224 | 2026-07-06T17:34:57Z | 2026-07-06T17:40:41.224479+00:00 | runs/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/probe/attempt-1/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-tep4-f05c88-sparse-a1-20260706t17413 | glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | sparse | 478.533 | 2026-07-06T17:42:21Z | 2026-07-06T17:50:19.533029+00:00 | runs/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/sparse/attempt-1/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-audit-a1-20260706t170905z | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | audit | 759.370 | 2026-07-06T17:10:02Z | 2026-07-06T17:22:41.370343+00:00 | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/audit/attempt-1/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-cv-rerun-a1-20260706t1725 | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | cv_rerun | 318.926 | 2026-07-06T17:26:20Z | 2026-07-06T17:31:38.925880+00:00 | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/cv_rerun/attempt-1/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-probe-a2-20260706t164613z | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | probe | 368.963 | 2026-07-06T16:46:54Z | 2026-07-06T16:53:02.962764+00:00 | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/probe/attempt-2/raw/resource-wall-clock.json |
| fpm-glm52-nvfp4-tp4-3ec7d4-sparse-a1-20260706t165825 | glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | sparse | 519.034 | 2026-07-06T16:59:13Z | 2026-07-06T17:07:52.034418+00:00 | runs/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/sparse/attempt-1/raw/resource-wall-clock.json |

| Stage | Successful runs | Seconds |
| --- | --- | --- |
| aligned_validation | 7 | 4264.145 |
| audit | 1 | 759.370 |
| cv_rerun | 1 | 318.926 |
| probe | 3 | 1111.834 |
| sparse | 3 | 1593.650 |

## Single-Engine prewarm experiments

| Candidate | Attempt | Prewarm | Completed prewarm | Formal points | Sweep s | Job s | Prefill high-CV | Decode high-CV | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | attempt-7 | prefill B=8 S=16384 P=0 | 1 | 177 | 603.431 | 929.335 | 0 | 14 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-7/raw/artifacts/benchmark.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | attempt-8 | prefill B=8 S=16384 P=0 | 1 | 177 | 608.037 | 959.047 | 0 | 13 | runs/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/aligned_validation/attempt-8/raw/artifacts/benchmark.json |

Engine prewarm observations are explicitly excluded from both the formal result count and case-sweep timing. A successful 177-point run can still fail the measurement-quality gate when too many per-point five-repeat CV values exceed 10%.

## Current cluster gate

No cluster preflight has been captured.

## Accuracy and timing status

| Candidate | Validation stage | Phase | Sampler | Predictor | Method status | Held-out | MAPE % | Median APE % | P95 APE % | Status | Quality | Overall | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | partitioned_validation | prefill | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 74 | 4.243 | 3.265 | 11.668 | passed | True | True | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-partitioned/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | partitioned_validation | decode | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 103 | 4.450 | 2.838 | 12.332 | passed | True | True | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-partitioned/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | prefill | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 74 | 4.321 | 2.844 | 14.385 | passed | False | False | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-single-engine-prewarm/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | decode | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 103 | 6.228 | 3.597 | 19.355 | passed | False | False | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-single-engine-prewarm/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | prefill | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 74 | 4.284 | 2.980 | 12.678 | passed | False | False | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-single-engine-prewarm-attempt8/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | aligned_validation | decode | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 103 | 6.363 | 3.741 | 19.525 | passed | False | False | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-single-engine-prewarm-attempt8/accuracy.json |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | audit | prefill | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 74 | 5.956 | 3.716 | 17.888 | passed | False | False | derived/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/accuracy/audit-capacity-repaired-budget96/accuracy.json |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | audit | decode | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 94 | 4.475 | 3.798 | 10.083 | passed | False | False | derived/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/accuracy/audit-capacity-repaired-budget96/accuracy.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | audit | prefill | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 74 | 5.866 | 4.461 | 15.420 | passed | False | False | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96/accuracy.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | audit | decode | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 100 | 6.733 | 4.211 | 21.073 | passed | False | False | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96/accuracy.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | audit | prefill | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 74 | 5.854 | 4.426 | 15.387 | passed | False | False | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-cv-merged/accuracy.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | audit | decode | anchors_halton_workload_maximin | workload_log_latency_local_quadratic12 | frozen_before_validation | 100 | 6.359 | 4.250 | 20.628 | passed | False | False | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-cv-merged/accuracy.json |

Accuracy may be promoted only when the selection and predictor were frozen before the validation labels, with at least 32 non-overlapping held-out points per phase and thresholds `MAPE < 10.0%`, `P95 APE < 30.0%`. Median APE is diagnostic only.

### Frozen confirmatory sampler comparison

| Candidate | Budget | Sampler | Phase | Held-out | MAPE % | Median APE % | P95 APE % | Max APE % | Status | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | prefill | 74 | 4.243 | 3.265 | 11.668 | 17.777 | passed | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-partitioned/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | decode | 103 | 4.450 | 2.838 | 12.332 | 19.249 | passed | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-partitioned/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | prefill | 74 | 4.321 | 2.844 | 14.385 | 25.919 | passed | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-single-engine-prewarm/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | decode | 103 | 6.228 | 3.597 | 19.355 | 31.613 | passed | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-single-engine-prewarm/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | prefill | 74 | 4.284 | 2.980 | 12.678 | 24.927 | passed | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-single-engine-prewarm-attempt8/accuracy.json |
| glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | decode | 103 | 6.363 | 3.741 | 19.525 | 30.986 | passed | derived/glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-single-engine-prewarm-attempt8/accuracy.json |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | 96 | anchors_halton_workload_maximin | prefill | 74 | 5.956 | 3.716 | 17.888 | 34.529 | passed | derived/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/accuracy/audit-capacity-repaired-budget96/accuracy.json |
| glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto | 96 | anchors_halton_workload_maximin | decode | 94 | 4.475 | 3.798 | 10.083 | 13.092 | passed | derived/glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1__be_baseline_auto/accuracy/audit-capacity-repaired-budget96/accuracy.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | prefill | 74 | 5.866 | 4.461 | 15.420 | 30.530 | passed | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96/accuracy.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | decode | 100 | 6.733 | 4.211 | 21.073 | 24.417 | passed | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96/accuracy.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | prefill | 74 | 5.854 | 4.426 | 15.387 | 30.530 | passed | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-cv-merged/accuracy.json |
| glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto | 96 | anchors_halton_workload_maximin | decode | 100 | 6.359 | 4.250 | 20.628 | 24.438 | passed | derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/accuracy/audit-capacity-repaired-budget96-cv-merged/accuracy.json |

## AIC format

The direct consumer contract is frozen in `config/aic_fpm_contract.json` against AIC commit `2cd0c07f2dd8ef0efa7e3ba4cfafe04d7b087413`. `aic_export.py` emits the nested Dynamo FPM v1 iterations consumed by `RustForwardPassPerfModel.tune_with_fpms()`, preserving one FPM per attention-DP rank and measured repeat; `wall_time` remains seconds. `scripts/tune_aic_from_export.py` is the executable reader round-trip.

The flat `fpm_forward_perf` JSONL/CSV/optional-Parquet files are analytical companions, **not** AIC's direct tuning input. They retain model/topology/phase/local-global batch/ISL/step/capture/repeat/rank statistics. AIC's native base estimate preserves Prefill B/S through `num_prefill_requests` and per-request length, but its current correction/regression feature for Prefill is only `sum_prefill_tokens`; if native compilation falls back to regression, shapes with equal `B×S` become indistinguishable. Promotion remains gated until both models have capability and accuracy passes.

Local compiled-consumer availability: `not_checked` (no environment evidence). Source/hash contract and export-shape tests pass, but an actual Rust consumer round-trip must remain unclaimed until the compiled `aiconfigurator_core` module is installed and a formal export exists.

No AIC export exists because no candidate has passed the formal accuracy gate.

## Reproduction entry points

```bash
python3 scripts/bootstrap_campaign.py
python3 scripts/preflight.py --all
bash scripts/run_tests.sh
python3 scripts/inventory_assets.py
```

When capacity becomes available, create a fresh run-spec and call `scripts/execute_stage.sh`; do not reuse attempts 1-3. The controller captures evidence before `scripts/cleanup_run.sh` and verifies no run-labeled object remains.
