# P0 Phase 1 Seed-Contract Report

## 1. Status

**READY** — CPU seed-contract verification complete. Environment operational for Phase 2 (GPU rollout smoke).

## 2. Scope

**Did:**
- Verified PR #60 seed tests pass (17/17 CPU).
- Verified all existing CPU tests pass on PR #60 (67/67).
- Audited the complete seed code path from trainer → agent loop → sampling params → vLLM-Omni request boundary.
- Extracted the behavioral contract from code and tests.
- Cataloged existing tests with their coverage boundaries.
- Identified verified vs. unverified behaviors.

**Did not:**
- Run GPU rollout tests (need model weights).
- Modify any source code.
- Download model weights.
- Run full RL training.

## 3. Environment

- **Workspace:** `/root/gpufree-data/verl_omni_determinism/`
- **Active branch:** `pr-60-deterministic-seeding` (commit `4e6988793be3d1bd422f13b97e1844ba0ec0902d`)
- **Python:** 3.13.9
- **PyTorch:** 2.11.0+cu130
- **CUDA:** 12.8 (nvcc) / Driver 580.126.09 (CUDA 13.0)
- **GPU:** 1x RTX 4090 (24 GB)
- **verl:** 0.8.0.dev0 (from pinned git commit `b1e4c627`)
- **vllm:** 0.20.2
- **vllm-omni:** 0.20.1.dev86+gc7178d89b (pinned install)

## 4. Code Path Map

### 4.1 Trainer → meta_info seed injection

**File:** `verl_omni/trainer/diffusion/ray_diffusion_trainer.py`
**Class:** `PolicyGradientRayTrainer(BaseRayDiffusionTrainer)` (line 830)

```
fit() loop:
  self.global_steps = 0                                   # line 893
  self.global_steps += 1                                  # line 915  (first step = 1)

  for each batch:
    gen_batch.meta_info["global_steps"] = self.global_steps       # line 952
    data_seed = self.config.data.get("seed")                     # line 955
    if data_seed is not None:
      gen_batch.meta_info["rollout_seed"] = int(data_seed) + self.global_steps - 1  # line 957
    gen_batch.repeat(repeat_times=rollout.n, interleave=True)    # line 959-960
    self.async_rollout_manager.generate_sequences(gen_batch)     # line 967
    ...
    self.global_steps += 1                                       # line 1107
```

**Key observation:** Steps are 1-indexed. `rollout_seed = data_seed + step - 1`, so:
- Step 1: `rollout_seed = data_seed + 0 = data_seed`
- Step 2: `rollout_seed = data_seed + 1`
- etc.

`data.seed=null` (default) → `rollout_seed` is NOT injected → seeding disabled end-to-end.

### 4.2 Agent loop → per-rollout seed derivation

**File:** `verl_omni/agent_loop/diffusion_agent_loop.py`
**Class:** `DiffusionAgentLoopWorker` (line 113)

**Constants (lines 48-49, PR #60 only):**
```python
_PER_ROLLOUT_SEED_STRIDE = 1_000_003
_MAX_SEED = (1 << 63) - 1
```

**Pure helpers (lines 52-74, PR #60 only):**
```python
def _derive_rollout_seed(base_seed: int, rollout_index: int) -> int:
    return (int(base_seed) * _PER_ROLLOUT_SEED_STRIDE + int(rollout_index)) % _MAX_SEED

def _maybe_per_rollout_seeds(meta_info: dict, batch_size: int) -> Optional[list[int]]:
    base = meta_info.get("rollout_seed")
    if base is None:
        return None
    base = int(base)
    return [_derive_rollout_seed(base, i) for i in range(batch_size)]
```

**generate_sequences() (lines 162-217, PR #60 modifies lines 189-211):**
```python
is_validate = batch.meta_info.get("validate", False)
per_rollout_seeds: Optional[list[int]] = None

if is_validate:
    sampling_params["seed"] = config.val_kwargs.seed     # constant, NOT derived
else:
    sampling_params["global_steps"] = batch.meta_info["global_steps"]
    per_rollout_seeds = _maybe_per_rollout_seeds(batch.meta_info, len(batch))

for i in range(len(batch)):
    task_sampling_params = sampling_params
    if per_rollout_seeds is not None:
        task_sampling_params = dict(sampling_params)       # shallow copy
        task_sampling_params["seed"] = per_rollout_seeds[i]  # per-rollout override
    tasks.append(asyncio.create_task(self._run_agent_loop(task_sampling_params, **kwargs)))
```

### 4.3 Agent loop → rollout adapter (via vLLM-Omni)

**File:** `verl_omni/agent_loop/diffusion_agent_loop.py`
**Method:** `_run_agent_loop` (lines 219-241)

```python
agent_loop = hydra.utils.instantiate(config=agent_loop_config, ...)
output: DiffusionAgentLoopOutput = await agent_loop.run(sampling_params, **kwargs)
```

The `agent_loop.run(sampling_params, ...)` eventually calls the vLLM-Omni async server.

### 4.4 vLLM-Omni request boundary: sampling_params → OmniDiffusionSamplingParams

**File:** `verl_omni/workers/rollout/vllm_rollout/vllm_omni_async_server.py`
**Class:** `vLLMOmniHttpServer`
**Method:** `generate` (lines 155-259)

```python
# Partition incoming dict into known fields vs extra_args
for k, v in sampling_params.items():
    if hasattr(OmniDiffusionSamplingParams, k):
        sampling_kwargs[k] = v     # "seed" lands here
    else:
        extra_args[k] = v           # "global_steps", "sde_window_seed" etc. land here
sampling_kwargs["extra_args"] = extra_args
diffusion_sampling_params = OmniDiffusionSamplingParams(**sampling_kwargs)

# Forward to vLLM-Omni engine
generator = self.engine.generate(
    prompt=custom_prompt,
    request_id=request_id,
    sampling_params_list=[diffusion_sampling_params],
)
```

**OmniDiffusionSamplingParams.seed** (from installed vllm-omni `vllm_omni.inputs.data`):
- Type: `int | None`, default `None`
- When `None`: generator is not seeded → random noise (current default)
- When set: the rollout adapter creates `torch.Generator(device).manual_seed(seed)`

### 4.5 Rollout adapter: seed → torch.Generator

**File:** `verl_omni/pipelines/qwen_image_flow_grpo/vllm_omni_rollout_adapter.py`
**Class:** `QwenImagePipelineWithLogProb`
**Method:** `forward` (around line 386)

```python
generator = sampling_params.generator or generator
if generator is None and sampling_params.seed is not None:
    generator = torch.Generator(device=self.device).manual_seed(sampling_params.seed)
```

The generator is then used for both the initial latent draw (`torch.randn`) and per-step SDE noise. **One generator, one seed** — the generator state is consumed sequentially.

### 4.6 SDE Window Seed (independent from rollout seed)

**File:** `verl_omni/pipelines/qwen_image_mix_grpo/vllm_omni_rollout_adapter.py`
**Class:** `QwenImageMixGRPOPipelineWithLogProb`

For MixGRPO `random` strategy (line 85):
```python
start = _random.Random(int(sde_window_seed) + global_steps).randint(envelope_start, max_start)
```

This is a **second, independent** seed path using `sde_window_seed` (from `config.rollout.algo.sde_window_seed`), NOT the `rollout_seed` from the trainer. It only controls SDE window position, not the noise itself.

### 4.7 Config files

| Config | Field | Default | Role |
|--------|-------|---------|------|
| `data/legacy_data.yaml` | `seed` | `null` | Trainer data shuffling + rollout RNG master switch |
| `diffusion/actor/diffusion_actor.yaml` | `rollout_n` | `${oc.select:...}` | GRPO group size |
| `diffusion/actor/diffusion_actor.yaml` | `data_loader_seed` | `42` | Mini-batch construction seed |
| `diffusion/engine/diffusion_fsdp.yaml` | `seed` | `42` | Engine random seed |
| `diffusion/rollout/diffusion_rollout.yaml` | `n` | `1` | Num rollouts per prompt |
| `diffusion/rollout/diffusion_rollout.yaml` | `algo.sde_window_seed` | `0` | MixGRPO window RNG seed |
| `diffusion/rollout/diffusion_rollout.yaml` | `algo.sample_strategy` | `random` | Window positioning strategy |

## 5. PR #60 Contract

PR #60 proposes three new elements:

### 5.1 Seed derivation function

```
_derive_rollout_seed(base_seed, rollout_index)
  = (base_seed × 1_000_003 + rollout_index) mod (2^63 − 1)
```

Properties:
- **Deterministic:** pure function of `(base_seed, rollout_index)`.
- **Distinct per index:** `_derive_rollout_seed(B, i) ≠ _derive_rollout_seed(B, j)` for `i ≠ j`.
- **Distinct per step base:** `_derive_rollout_seed(B, i) ≠ _derive_rollout_seed(B+1, i)` for all `i < 512`.
- **Bounded:** result always in `[0, 2^63−1)`, safe for `torch.Generator.manual_seed`.
- **Base=0 handled:** `_derive_rollout_seed(0, i) = i` (identity, still distinct).
- **String/base coercion:** `int(base)` called before arithmetic, so `numpy.int64` and string `"42"` are accepted.

### 5.2 Per-step base derivation

```
per_step_base = int(data_seed) + int(global_step) - 1
```

Steps are **1-indexed** (trainer starts at 1 after `self.global_steps += 1` on line 915):
- Step 1 uses base `data_seed + 0 = data_seed`.
- Step N uses base `data_seed + N − 1`.

### 5.3 Enable/disable contract

- `data.seed=null` (config default) → `rollout_seed` is NOT injected → `_maybe_per_rollout_seeds` returns `None` → agent loop does NOT override per-rollout seed → noise is random (prior behavior preserved).
- `data.seed=42` → `rollout_seed` IS injected → each rollout gets a distinct deterministic seed → checkpoints + retries reproduce.

### 5.4 Validation independence

Validation uses `config.val_kwargs.seed` directly (constant), NOT the per-step `rollout_seed`. Training RNG stream and validation RNG stream are independent.

## 6. Existing Tests

### 6.1 PR #60 tests (branch: `pr-60-deterministic-seeding`)

| # | Test | CPU/GPU | Model? | Verifies |
|---|------|---------|--------|----------|
| 1 | `test_derive_seed_unique_within_group` | CPU | No | All (prompts × n_rollouts) seeds distinct in batch |
| 2 | `test_derive_seed_deterministic_across_runs` | CPU | No | Same (base, i) → same seed across calls |
| 3 | `test_derive_seed_changes_across_steps` | CPU | No | base=B vs base=B+1: all 512 indices differ |
| 4 | `test_derive_seed_within_int64` | CPU | No | Big base (2^60-7) produces in-bounds seeds |
| 5 | `test_derive_seed_first_index_close_to_base` | CPU | No | Formula matches manual computation |
| 6 | `test_derive_seed_handles_zero_base` | CPU | No | base=0 produces [0,1,2,...] still distinct |
| 7 | `test_initial_latent_deterministic_for_same_seed` | CPU | No | Same (data_seed, step, index) → identical latent |
| 8 | `test_initial_latent_diverse_within_one_rollout_step` | CPU | No | 16 rollouts all have distinct initial latents |
| 9 | `test_initial_latent_changes_across_training_steps` | CPU | No | Same index, steps 1..16: all latents distinct |
| 10 | `test_sde_trajectory_deterministic_and_diverse_within_step` | CPU | No | Full SDE trajectory: deterministic per seed, distinct per rollout index |
| 11 | `test_validation_seed_is_independent_of_training_seed` | CPU | No | val_seed constant across steps; train seeds vary |
| 12 | `test_disable_seed_returns_none_when_rollout_seed_absent` | CPU | No | No `rollout_seed` in meta → returns None |
| 13 | `test_disable_seed_returns_none_when_rollout_seed_is_null` | CPU | No | `rollout_seed=None` → returns None |
| 14 | `test_enable_seed_returns_unique_per_rollout_seeds` | CPU | No | `rollout_seed=42, batch=8` → 8 distinct, matching _derive |
| 15 | `test_enable_seed_accepts_numpy_int_like_base` | CPU | No | String `"42"` coerced to int 42 |
| 16 | `test_initial_latent_identical_across_tp_ranks` | CPU | No | Same seed → TP ranks produce bit-identical noise |
| 17 | `test_initial_latent_different_across_dp_ranks` | CPU | No | DP rank index slices → pairwise distinct latents |

### 6.2 Main branch CPU tests (branch: `main`)

| File | Tests | CPU/GPU | Model? | Verifies |
|------|-------|---------|--------|----------|
| `tests/pipelines/test_diffusion_model_base_on_cpu.py` | 3 | CPU | No | Diffusion model base class construction |
| `tests/trainer/diffusion/test_diffusion_core_algos_on_cpu.py` | 10 | CPU | No | Core algorithm computations |
| `tests/trainer/diffusion/test_diffusion_metric_utils_on_cpu.py` | 17 | CPU | No | Metric computation utilities |
| `tests/trainer/diffusion/test_diffusion_registry_on_cpu.py` | 22 | CPU | No | Model/algorithm registry |
| `tests/workers/config/test_diffusion_config_on_cpu.py` | 12 | CPU | No | Config schema validation |
| `tests/utils/test_padding_on_cpu.py` | 3 | CPU | No | Tensor padding utilities |

### 6.3 Skipped tests

| File | Reason |
|------|--------|
| `tests/agent_loop/test_diffusion_agent_loop.py` | Needs `/root/models/tiny-random/Qwen-Image` |
| `tests/workers/rollout/rollout_vllm/test_vllm_omni_generate.py` | Import error (pyaudioop, Python 3.13 incompatibility) |
| `tests/workers/rollout/rollout_vllm/test_vllm_omni_generate_npu.py` | Import error (pyaudioop, Python 3.13 incompatibility) |

## 7. Test Results

### PR #60 seed tests

```bash
cd /root/gpufree-data/verl_omni_determinism/repos/verl-omni
git checkout pr-60-deterministic-seeding
source /root/gpufree-data/verl_omni_determinism/env/env.sh
.venv/bin/python -m pytest -q \
  tests/agent_loop/test_diffusion_agent_loop_seed_on_cpu.py -v
```

**Result: 17 passed, 0 failed**

### Main branch CPU tests (same on PR #60)

```bash
.venv/bin/python -m pytest -q \
  tests/pipelines/test_diffusion_model_base_on_cpu.py \
  tests/trainer/diffusion/test_diffusion_core_algos_on_cpu.py \
  tests/trainer/diffusion/test_diffusion_metric_utils_on_cpu.py \
  tests/trainer/diffusion/test_diffusion_registry_on_cpu.py \
  tests/workers/config/test_diffusion_config_on_cpu.py \
  tests/utils/test_padding_on_cpu.py
```

**Result: 67 passed, 0 failed**

**Total: 84 passed, 0 failed**

## 8. Verified Behaviors

### Pure function properties (CPU, no model)
- `_derive_rollout_seed` is deterministic, injective within practical ranges, bounded to `[0, 2^63)`.
- Zero base handled without crash.
- String/int64 coercion works.

### Noise determinism (CPU, no model)
- Same `(data_seed, global_step, rollout_index)` → bit-identical initial latent.
- Same seed → bit-identical full SDE trajectory (initial latent + per-step noise).

### Noise diversity (CPU, no model)
- Within one step: all rollout indices produce pairwise-distinct initial latents (prevents advantage collapse bug).
- Across steps: same rollout index produces different latents at different steps (prevents correlated trajectory bug).
- Across DP ranks: disjoint index slices → pairwise-distinct seeds and latents.

### TP invariance (CPU, no model)
- Same per-rollout seed → bit-identical noise across simulated TP ranks (required for diffusion TP).

### Enable/disable (CPU, no model)
- `data.seed=null` or absent `rollout_seed` → seeding disabled → returns None.
- `data.seed=42` → seeding enabled → batch_size per-rollout seeds.

### Validation independence (CPU, no model)
- Validation uses constant `val_kwargs.seed`, training uses per-step `rollout_seed`. Streams do not collide.

## 9. Remaining Gaps

### CPU-level gaps (no GPU/model required)
1. **Config integration test:** No test verifies that `data.seed=42` in a real Hydra config actually flows through `PolicyGradientRayTrainer.fit()` into `gen_batch.meta_info["rollout_seed"]`.
2. **Agent loop integration test:** No test exercises `DiffusionAgentLoopWorker.generate_sequences()` with a real `DataProto` batch to verify the full `sampling_params` construction (the existing `test_diffusion_agent_loop.py` needs a model).
3. **SDE window seed independence:** No test verifies that `sde_window_seed` path (MixGRPO) is independent from `rollout_seed` path (FlowGRPO).

### GPU/runtime gaps (need vLLM-Omni + model weights)
4. **vLLM-Omni request payload:** No end-to-end test verifying that `sampling_params["seed"]` survives serialization to `OmniDiffusionSamplingParams.seed` inside the vLLM-Omni engine.
5. **Generator creation/recreation:** No test verifying that the rollout adapter's `torch.Generator(device).manual_seed(seed)` actually produces the same noise as the CPU test's generator.
6. **Same-request image repeatability:** No test verifying that two identical requests (same prompt, same seed) produce pixel-identical output images.
7. **Batch invariance:** No test verifying that the i-th prompt in a batch produces the same image regardless of batch composition (i.e., seed[i] depends only on `rollout_seed` + i, not on other prompts).
8. **GPU deterministic flags:** No test with `torch.use_deterministic_algorithms(True)` or `CUBLAS_WORKSPACE_CONFIG`.
9. **Qwen-Image full pipeline:** No test with actual Qwen-Image weights.
10. **Cross-backend consistency:** No test comparing vLLM-Omni rollout output vs raw diffusers output with the same seed.

## 10. Recommended Next Step

**Add a CPU-level config-integration smoke test** that verifies the full seed plumbing from Hydra config through trainer meta_info construction, WITHOUT requiring model weights.

This would:
- Instantiate `PolicyGradientRayTrainer` config with `data.seed=42`.
- Verify `_per_step_base_seed(data_seed, global_step)` contract.
- Verify `rollout_seed` would be injected into `gen_batch.meta_info` (mock the rollout manager to avoid actual generation).
- Verify `_maybe_per_rollout_seeds` is called during training path (not validation path).

This fills gap #1 above and bridges the unit tests (already passing) to the trainer integration.
