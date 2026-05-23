# P0 Phase 2 — Config-Integration Patch Report

## 1. Branch and Commit Before Patch

- **Branch:** `pr-60-deterministic-seeding`
- **Commit:** `4e6988793be3d1bd422f13b97e1844ba0ec0902d`
- **Date:** 2026-05-23

## 2. Files Changed

| File | Change | Lines |
|------|--------|-------|
| `verl_omni/agent_loop/diffusion_agent_loop.py` | ADD `_build_rollout_seed` helper (15 lines) | +15 |
| `verl_omni/trainer/diffusion/ray_diffusion_trainer.py` | Use `_build_rollout_seed` instead of inline computation; add import | +4 / -3 |
| `tests/agent_loop/test_diffusion_rollout_seed_config_integration_on_cpu.py` | NEW test file (14 tests) | +220 |
| **Total** | | **+239 / -3** |

## 3. Exact Test Cases Added

1. **`test_build_rollout_seed_first_step_uses_base_seed`** — `_build_rollout_seed(1234, 1) == 1234`
2. **`test_build_rollout_seed_second_step_increments_once`** — `_build_rollout_seed(1234, 2) == 1235`
3. **`test_build_rollout_seed_later_step`** — `_build_rollout_seed(42, 100) == 141`
4. **`test_build_rollout_seed_none_disables`** — `_build_rollout_seed(None, *) is None`
5. **`test_build_rollout_seed_zero_is_valid`** — `_build_rollout_seed(0, 1) == 0`
6. **`test_build_rollout_seed_numpy_int_is_coerced`** — np.int64 inputs handled correctly
7. **`test_build_rollout_seed_deterministic`** — same inputs → same output across calls
8. **`test_pipeline_data_seed_none_no_seeds`** — full pipeline: data_seed=None → None
9. **`test_pipeline_first_step_unique_seeds`** — config→meta_info→per-rollout seeds, all distinct
10. **`test_pipeline_step_increment_changes_all_seeds`** — step N vs N+1: all 16 indices differ
11. **`test_pipeline_seeds_deterministic`** — full pipeline is pure function of inputs
12. **`test_pipeline_large_step_no_overflow`** — step 100000 produces in-bounds seeds
13. **`test_sampling_params_seed_override_contract`** — mocked sampling_params dict with per-rollout seed injection
14. **`test_sampling_params_seed_not_injected_when_disabled`** — no seed mutation when disabled

## 4. Exact Commands Run

```bash
# Activate environment
source /root/gpufree-data/verl_omni_determinism/env/env.sh

# PR #60 seed tests + new config-integration tests
.venv/bin/python -m pytest -q \
  tests/agent_loop/test_diffusion_agent_loop_seed_on_cpu.py \
  tests/agent_loop/test_diffusion_rollout_seed_config_integration_on_cpu.py \
  -v

# Full CPU suite (all 8 test files)
.venv/bin/python -m pytest -q \
  tests/pipelines/test_diffusion_model_base_on_cpu.py \
  tests/trainer/diffusion/test_diffusion_core_algos_on_cpu.py \
  tests/trainer/diffusion/test_diffusion_metric_utils_on_cpu.py \
  tests/trainer/diffusion/test_diffusion_registry_on_cpu.py \
  tests/workers/config/test_diffusion_config_on_cpu.py \
  tests/utils/test_padding_on_cpu.py \
  tests/agent_loop/test_diffusion_agent_loop_seed_on_cpu.py \
  tests/agent_loop/test_diffusion_rollout_seed_config_integration_on_cpu.py \
  -v
```

## 5. Pass/Fail Counts

| Suite | Tests | Pass | Fail |
|-------|-------|------|------|
| New config-integration | 14 | 14 | 0 |
| Existing PR #60 seed | 17 | 17 | 0 |
| Existing main CPU | 67 | 67 | 0 |
| **Total** | **98** | **98** | **0** |

## 6. Runtime Behavior Changed

**None.** The trainer's `fit()` loop produces identical `gen_batch.meta_info["rollout_seed"]` values. The change is purely structural: the same mathematical expression `int(data_seed) + global_steps - 1` with the same `None` guard is now factored through `_build_rollout_seed()`, which makes it independently testable.

## 7. Why This Closes the Config-to-Meta_info Gap

Before this patch, the trainer's seed injection (lines 955-957) could only be tested by:
- Running the full trainer with Ray, models, and vLLM-Omni (heavy, GPU-only), OR
- Reasoning about the code and trusting manual review (not automated).

After this patch:
- The seed injection logic is a pure function `_build_rollout_seed(data_seed, global_steps)`.
- 7 tests directly verify its contract (None handling, step indexing, coercion, determinism).
- 7 additional tests verify the full pipeline: config → meta_info → per-rollout seeds → sampling_params dict.
- All tests are CPU-only, require no models, and run in <1 second.

## 8. Remaining Gaps

| Gap | Phase | Requires |
|-----|-------|----------|
| GPU same-request image repeatability | Phase 3 | vLLM-Omni + model weights + GPU |
| vLLM-Omni request payload end-to-end | Phase 3 | vLLM-Omni + model weights |
| Batch invariance (seed[i] independent of batch_size) | Phase 2 | Already tested implicitly; formal test if needed |
| Strict CUDA deterministic mode | Phase 3 | GPU + `torch.use_deterministic_algorithms` |
| sde_window_seed path alongside rollout_seed | Phase 2 | MixGRPO config integration test |
| Qwen-Image real model path | Phase 3 | Model weights |
| Cross-backend diffusers consistency | Phase 4 | Model weights + reference diffusers pipeline |
