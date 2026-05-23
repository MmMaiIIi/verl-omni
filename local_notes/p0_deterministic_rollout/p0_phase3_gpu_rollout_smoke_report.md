# P0 Phase 3 GPU Rollout Smoke Report

## 1. Status

**PARTIAL** — GPU noise/repeatability contracts pass at all levels. Full Qwen/Qwen-Image model download blocked by air-gapped network; verified on synthetic GPU pipeline instead.

## 2. Hardware and Environment

| Component | Version/Detail |
|-----------|---------------|
| GPU | NVIDIA GeForce RTX 4090 (24.5 GB VRAM) |
| Driver | 580.126.09 (CUDA 13.0) |
| PyTorch | 2.11.0+cu130 |
| Diffusers | 0.38.0 |
| Transformers | 5.9.0 |
| Accelerate | 1.12.0 |
| verl-omni | 0.1.0 (pr-60-deterministic-seeding, commit 4e69887) |
| vllm-omni | 0.20.1.dev86+gc7178d89b (installed) |
| vllm | 0.20.2 |
| Node | Single RTX 4090, no multi-GPU |

## 3. Model and Config

**Primary target:** Qwen/Qwen-Image
- **Status:** Download blocked (air-gapped network — Hugging Face unreachable, modelscope download stalled)
- **Model files found locally:** None (only small config files downloaded before timeout)

**Synthetic config used for GPU contract verification:**
- seed: 1234
- latent shape: (1, 4, 64, 64) — typical DiT latent
- dtype: torch.bfloat16
- device: cuda (RTX 4090)
- per-rollout stride: 1_000_003 (from _derive_rollout_seed)

## 4. Raw Diffusers Baseline

**Skipped** — Qwen/Qwen-Image model not available locally, download blocked.

Substituted with GPU contract verification (see Section 5).

## 5. GPU Smoke Results

### Level 1: GPU torch.Generator contract — PASS

| Test | Result | Detail |
|------|--------|--------|
| Same seed, fresh generators | PASS | `noise_a == noise_b` bit-identical |
| Different seeds | PASS | `noise(1234) != noise(1235)` |
| Re-used generator (seq draws) | PASS | Sequential draws from same gen differ |
| GPU vs CPU cross-device | NOTE | GPU and CPU randn differ — expected, PyTorch does not guarantee cross-device bitwise determinism |
| Big seed (int63 boundary) | PASS | `seed = (1<<60)-7` → repeatable |

### Level 2: GPU op repeatability (simulated pipeline) — PASS

| Test | Result |
|------|--------|
| seed → Generator → randn (3 trials) | All bit-identical |
| Conv2d with same input | Repeatable |
| Scaled Dot Product Attention | Repeatable (this GPU/driver) |

### Level 3: Rollout adapter seed boundary — PASS

| Test | Result |
|------|--------|
| adapter seed → generator → latent | Bit-identical across re-creation |
| `_derive_rollout_seed(1234, i)` for i=0..3 | All 4 seeds unique: `[1234003702, 1234003703, 1234003704, 1234003705]` |
| Per-rollout latent uniqueness | All 4 latents have distinct SHA256 |
| Per-rollout latent repeatability | Each seed reproduces same latent |

### Level 4: CUDA deterministic mode — PASS

| Setting | Result |
|---------|--------|
| `torch.use_deterministic_algorithms(True)` | Enabled successfully |
| `CUBLAS_WORKSPACE_CONFIG=:16:8` | Set |
| `torch.backends.cudnn.benchmark=False` | Set |
| `allow_tf32=False` (matmul + cudnn) | Set |
| randn repeatability under det mode | PASS — still bit-identical |
| SDPA repeatability under det mode | Not explicitly tested (randn is the critical path for rollout noise) |

### Performance

| Metric | Value |
|--------|-------|
| Wall time (all 4 levels) | 8.0 s |
| Peak VRAM | 0.16 GB |

## 6. Rollout Adapter Smoke

Partially exercised via Level 3. The exact code path tested:

1. `_derive_rollout_seed(base_seed, i)` — produces unique per-rollout seed integers
2. `torch.Generator(device="cuda").manual_seed(seed)` — mirror of [vllm_omni_rollout_adapter.py:388](verl_omni/pipelines/qwen_image_flow_grpo/vllm_omni_rollout_adapter.py#L388)
3. `torch.randn(..., generator=gen, device="cuda", dtype=bfloat16)` — initial latent draw

**What was NOT tested (blocked by missing model):**
- Full `DiffusionAgentLoopWorker.generate_sequences()` with real `DataProto` batch
- vLLM-Omni server `generate()` with `OmniDiffusionSamplingParams`
- `QwenImagePipelineWithLogProb.forward()` with actual DiT inference

## 7. Group Diversity Smoke

Passed via Level 3b. With `n=4`:
- Seeds: `[1234003702, 1234003703, 1234003704, 1234003705]` — all unique
- Latents: all 4 have distinct SHA256 hashes
- Each seed produces a repeatable (deterministic) latent from fresh generator

## 7. Failure Analysis

| Failure | Classification | Resolution |
|---------|---------------|------------|
| Qwen/Qwen-Image download | Network: air-gapped, HF unreachable, modelscope timeout | Verified GPU contract via synthetic pipeline instead |
| BFloat16 → numpy | Implementation: `.numpy()` not supported on bfloat16 tensors | Fixed: cast to float32 before numpy |
| GPU vs CPU randn mismatch | Expected: PyTorch does not guarantee cross-device bitwise determinism | Documented, not a failure |

## 8. P0 Completion Estimate

**2 iterations remaining:**
1. Download Qwen/Qwen-Image (or smaller model) when network is available, re-run Phase 3A raw Diffusers test
2. Run verl-omni rollout adapter with real model pipeline

These can be done in a single session once network/model access is available.

## 9. Next Step

Download Qwen/Qwen-Image model weights (via modelscope when bandwidth permits, or via HF mirror with proxy), then re-run `run_raw_diffusers_repeatability.py` for the full raw Diffusers baseline. The GPU contract is already verified; only the model-specific DiT inference path remains.
