# Candidate Test Entrypoints for P0 Deterministic Rollout Smoke Test

**Date:** 2026-05-23

## Trainer Files (seed injection point)

- [ray_diffusion_trainer.py:957](../repos/verl-omni/verl_omni/trainer/diffusion/ray_diffusion_trainer.py#L957) — **PR #60 key change**: injects `rollout_seed = data.seed + global_steps - 1` into `gen_batch.meta_info`
- [ray_diffusion_trainer.py:789-813](../repos/verl-omni/verl_omni/trainer/diffusion/ray_diffusion_trainer.py#L789-L813) — data loader seeding, `rollout.n` usage
- [ray_diffusion_trainer.py:648-650](../repos/verl-omni/verl_omni/trainer/diffusion/ray_diffusion_trainer.py#L648-L650) — `DiffusionAgentLoopWorker` import and registration
- [ray_diffusion_trainer.py:893-915](../repos/verl-omni/verl_omni/trainer/diffusion/ray_diffusion_trainer.py#L893-L915) — main training loop, `global_steps` increment

## Diffusion Agent Loop (seed plumbing)

- [diffusion_agent_loop.py:48-74](../repos/verl-omni/verl_omni/agent_loop/diffusion_agent_loop.py#L48-L74) — **PR #60 core**: `_derive_rollout_seed`, `_maybe_per_rollout_seeds`, `_PER_ROLLOUT_SEED_STRIDE`, `_MAX_SEED`
- [diffusion_agent_loop.py:154-211](../repos/verl-omni/verl_omni/agent_loop/diffusion_agent_loop.py#L154-L211) — **PR #60**: `generate_sequences()` — sampling_params construction, per-rollout seed override
- [diffusion_agent_loop.py:84-208](../repos/verl-omni/verl_omni/agent_loop/diffusion_agent_loop.py#L84-L208) — `DiffusionAgentLoopWorker` class, `_run_agent_loop` method

## Qwen-Image FlowGRPO Rollout Adapter

- [vllm_omni_rollout_adapter.py:372-381](../repos/verl-omni/verl_omni/pipelines/qwen_image_flow_grpo/vllm_omni_rollout_adapter.py#L372-L381) — sampling_params extraction (height, width, num_inference_steps, noise_level, sde_window_size, sde_window_range)
- [vllm_omni_rollout_adapter.py:387-388](../repos/verl-omni/verl_omni/pipelines/qwen_image_flow_grpo/vllm_omni_rollout_adapter.py#L387-L388) — **PR #60**: `torch.Generator(device).manual_seed(sampling_params.seed)` — where the seed actually hits the RNG

## MixGRPO Rollout Adapter

- [mix_grpo/](../repos/verl-omni/verl_omni/pipelines/mix_grpo/) — MixGRPO pipeline directory (PR #58 adds MixGRPO algorithm support)

## vLLM Async Rollout Server (sampling_params forwarding)

- [vllm_omni_async_server.py:158-244](repos/verl-omni/verl_omni/workers/rollout/vllm_rollout/vllm_omni_async_server.py#L158-L244) — `generate()` method; constructs `OmniDiffusionSamplingParams` from `sampling_params` dict, forwards `logprobs`, `global_steps`

## Config Files (rollout.n / seed / sde_window_seed)

- [diffusion_actor.yaml](repos/verl-omni/verl_omni/trainer/config/diffusion/actor/diffusion_actor.yaml) — `rollout_n`, `data_loader_seed: 42`
- [diffusion_ref.yaml](repos/verl-omni/verl_omni/trainer/config/diffusion/ref/diffusion_ref.yaml) — `rollout_n`
- [diffusion_fsdp.yaml](repos/verl-omni/verl_omni/trainer/config/diffusion/engine/diffusion_fsdp.yaml) — `seed: 42`
- [_generated_diffusion_trainer.yaml](repos/verl-omni/verl_omni/trainer/config/_generated_diffusion_trainer.yaml) — `sde_window_seed: 0`, `seed: 42`, `data_loader_seed: 42`, `rollout_n`
- [legacy_data.yaml](repos/verl-omni/verl_omni/trainer/config/data/legacy_data.yaml) — `seed: null` (PR #60 adds seed documentation)
- [rollout.py](../repos/verl-omni/verl_omni/workers/config/diffusion/rollout.py#L49-L73) — `sde_window_seed: int = 0`, `seed: int = 42`

## Existing Tests

- [test_diffusion_agent_loop_seed_on_cpu.py](../repos/verl-omni/tests/agent_loop/test_diffusion_agent_loop_seed_on_cpu.py) — **PR #60 NEW**: 17 CPU tests covering `_derive_rollout_seed`, `_maybe_per_rollout_seeds`, RNG determinism/diversity, TP/DP invariants
- [test_diffusion_agent_loop.py](../repos/verl-omni/tests/agent_loop/test_diffusion_agent_loop.py) — existing integration test (needs tiny Qwen-Image model)
- [test_diffusion_config_on_cpu.py](../repos/verl-omni/tests/workers/config/test_diffusion_config_on_cpu.py) — 12 config validation tests
- [test_diffusion_core_algos_on_cpu.py](../repos/verl-omni/tests/trainer/diffusion/test_diffusion_core_algos_on_cpu.py) — 10 algorithm tests
- [test_diffusion_model_base_on_cpu.py](../repos/verl-omni/tests/pipelines/test_diffusion_model_base_on_cpu.py) — 3 model base class tests

## PR #60 Test Files (on pr-60-deterministic-seeding branch)

- [test_diffusion_agent_loop_seed_on_cpu.py](../repos/verl-omni/tests/agent_loop/test_diffusion_agent_loop_seed_on_cpu.py) — 17 tests, ALL PASSING

## vLLM-Omni Relevant Files (seed forwarding to vLLM-omni)

- [OmniDiffusionSamplingParams](repos/vllm-omni/vllm_omni/diffusion/data.py) — sampling params class used in vllm_omni_async_server
- [vLLM-omni issue #3435](https://github.com/vllm-project/vllm-omni/issues/3435) — likely related to seed/request plubming

## Key Import Path (for understanding the seed flow)

```
verl_omni.trainer.diffusion.ray_diffusion_trainer
  → meta_info["rollout_seed"] = data_seed + global_steps - 1
    → verl_omni.agent_loop.diffusion_agent_loop.DiffusionAgentLoopWorker
      → _maybe_per_rollout_seeds(meta_info, batch_size)
        → _derive_rollout_seed(base, i) for i in range(batch_size)
      → sampling_params["seed"] = per_rollout_seeds[i]
        → verl_omni.pipelines.qwen_image_flow_grpo.vllm_omni_rollout_adapter
          → torch.Generator(device).manual_seed(sampling_params.seed)
            → actual noise draw
```
