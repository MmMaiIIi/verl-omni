# P0 Phase 1 — Next Patch Implementation Checklist

**Status:** PR #60 provides the core seed derivation logic (all 17 CPU tests pass). The next patch bridges the gap from unit tests to trainer integration.

## Target Branch

`pr-60-deterministic-seeding` — all work should rebase on this branch since it already contains `_derive_rollout_seed`, `_maybe_per_rollout_seeds`, and the trainer `rollout_seed` injection.

## Files Likely to Change

| File | Change type | Rationale |
|------|------------|-----------|
| `tests/agent_loop/test_diffusion_agent_loop_seed_on_cpu.py` | ADD tests | Add config-integration and batch-invariance tests |
| `verl_omni/agent_loop/diffusion_agent_loop.py` | NO CHANGE | Seed derivation logic verified; only add if gaps found |
| `verl_omni/trainer/diffusion/ray_diffusion_trainer.py` | NO CHANGE | Trainer injection verified; only add if gaps found |
| `verl_omni/trainer/config/data/legacy_data.yaml` | NO CHANGE | Config contract already documented |

## Tests Likely to Add

### 1. Config-to-meta_info integration test (CPU, no model)

Verify that when `data.seed` is set in the OmegaConf config, the trainer's batch construction code would produce the correct `rollout_seed` in `meta_info`.

```python
def test_config_data_seed_flows_to_meta_info_rollout_seed():
    """When data.seed is set, meta_info['rollout_seed'] = data_seed + global_step - 1."""
    # Construct a minimal OmegaConf config
    # Simulate the trainer's batch construction logic
    # Assert gen_batch.meta_info["rollout_seed"] is computed correctly
```

### 2. Global steps 0-index vs 1-index contract test (CPU, no model)

Pin the exact contract that step 1 uses `base = data_seed` (not `data_seed + 1`).

```python
def test_first_step_uses_exact_data_seed_as_base():
    """Step 1 (global_steps=1 after increment) must use base = data_seed + 0."""
    # Given data_seed=42, global_steps=1
    # Then rollout_seed meta_info = 42 + 1 - 1 = 42
```

### 3. Batch invariance test (CPU, no model)

Verify that the i-th per-rollout seed depends only on `(rollout_seed, i)`, not on batch size or composition.

```python
def test_per_rollout_seed_invariant_to_batch_size():
    """Index i seed is independent of batch_size."""
    seeds_8 = _maybe_per_rollout_seeds({"rollout_seed": 42}, batch_size=8)
    seeds_16 = _maybe_per_rollout_seeds({"rollout_seed": 42}, batch_size=16)
    assert seeds_8 == seeds_16[:8]
```

### 4. Reused test from PR #60 (no changes needed)

All 17 existing tests should continue to pass after any additions.

## Exact Behaviors to Assert

| # | Behavior | Assertion |
|---|----------|-----------|
| 1 | Config `data.seed=42` → `meta_info["rollout_seed"] = 42 + step - 1` | Value equality at step 1, 2, N |
| 2 | Config `data.seed=null` → `meta_info` has NO `rollout_seed` key, or `None` | `_maybe_per_rollout_seeds` returns `None` |
| 3 | Validation path never uses `rollout_seed` | `is_validate=True` → `per_rollout_seeds` is `None` |
| 4 | `_derive_rollout_seed(B, i)` is batch-size-invariant | Seeds identical for same `i` across different `batch_size` |
| 5 | `per_rollout_seeds` length equals `len(batch)` not `rollout.n` | The agent loop iterates batch items, not groups |
| 6 | `global_steps` is forwarded as `sampling_params["global_steps"]` in training mode | Present in dict |
| 7 | `sde_window_seed` path is independent from `rollout_seed` path | Different config fields, different code paths |
| 8 | `sde_window_seed + global_steps` feeds `random.Random` not `torch.Generator` | Two separate RNG subsystems |

## Failure Report Fields

When a seed-contract test fails, the report should include:

```
- Test name:
- Expected seed / latent:
- Actual seed / latent:
- data_seed, global_step, rollout_index:
- Batch size / DP rank / TP rank:
- Whether the mismatch is in seed integer or in resulting latent:
- Config dump (data.seed, rollout.n, algo config):
```

## Out of Scope for This Patch

- GPU rollout smoke (Phase 2)
- vLLM-Omni request payload end-to-end test (needs model weights)
- Same-request image repeatability test (needs model weights + GPU)
- Cross-backend diffusers consistency (Phase 3)
- `torch.use_deterministic_algorithms` testing (Phase 2/3)
- Qwen-Image or any real model weight testing (Phase 2+)
- MixGRPO SDE window seed contract changes (PR #58 scope, not PR #60)
