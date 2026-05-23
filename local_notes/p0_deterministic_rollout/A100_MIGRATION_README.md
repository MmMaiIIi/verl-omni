# P0 Deterministic Rollout — A100 Migration Notes

This branch is a personal artifact branch for reproducing P0 deterministic rollout smoke tests on an A100 80GB machine.

## Current status

- CPU seed/config smoke: PASS (98 tests)
- GPU synthetic generator/latent smoke: PASS (GPU contract verified)
- Qwen/Qwen-Image model download: completed from ModelScope (31 files, 54 GB)
- RTX 4090 blocker: Qwen-Image transformer weights (38 GB) exceed 24 GB VRAM
- Next target: A100 80GB raw Diffusers Qwen-Image same-seed repeatability

## Do not commit

- model weights (.safetensors, .bin, .pt, .pth, .ckpt)
- Hugging Face cache
- ModelScope cache
- generated images (.png, .jpg)
- large logs
- .venv / .cache

## Reproduction order on A100

1. Create clean environment matching this repo's requirements.
2. Install verl-omni dependencies (see `verl_omni/agent_loop/diffusion_agent_loop.py` for import context).
3. Re-download Qwen/Qwen-Image into `/root/gpufree-data/models/Qwen/Qwen-Image` via ModelScope:
   ```
   python local_experiments/p0_gpu_rollout_smoke/download_qwen_image_modelscope.py
   ```
4. Run CPU tests first:
   ```
   pytest -q tests/agent_loop/ tests/pipelines/ tests/trainer/diffusion/ tests/workers/config/ tests/utils/ -v
   ```
5. Verify local load:
   ```
   python local_experiments/p0_gpu_rollout_smoke/check_qwen_image_local_load.py
   ```
6. Run raw Diffusers Qwen-Image repeatability (update script to use GPU instead of CPU offload):
   ```
   python local_experiments/p0_gpu_rollout_smoke/run_raw_diffusers_repeatability.py
   ```
7. Run rollout adapter smoke (seed path through `_derive_rollout_seed` → `torch.Generator`).

## Main branch for clean patch

See branch `p0/deterministic-rollout-seed-config-smoke` for the minimal source/test changes that could become an upstream PR.
