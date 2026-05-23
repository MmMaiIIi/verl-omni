# verl-omni Deterministic Rollout — Environment Setup Report

**Date:** 2026-05-23

## 1. Workspace Path

```
/root/gpufree-data/verl_omni_determinism/
```

## 2. Repo Commit Hashes

| Repo | Branch | Commit |
|------|--------|--------|
| verl-omni | main | `5060f0cdd0e8040769f262f603d17c7bb34c09ac` |
| verl-omni | pr-58-mixgrpo | `5ccca14bbbea949c9b35bd46089c96ed6b3a7c9f` |
| verl-omni | pr-60-deterministic-seeding | `4e6988793be3d1bd422f13b97e1844ba0ec0902d` |
| vllm-omni | main | `d01eaca39a747a8ef1273767f0f809c09dc494c4` |
| vllm-omni | pr-2724-diffusers-adapter | `ce3f90dc9aaf9e4991f2997126fc9fd98886d77b` |
| vllm-omni | pr-3096-diffusers-ci | `f61de07cfba8d422b25f5d01999b8a4bffe3be2e` |

## 3. Branches Fetched

All 6 branches above are available locally and can be checked out without network access.

## 4. Machine Info

- **Python:** 3.13.9 (conda)
- **PyTorch:** 2.11.0+cu130
- **CUDA:** 12.8 (nvcc) / Driver 580.126.09 (CUDA 13.0)
- **GPU:** 1x NVIDIA GeForce RTX 4090 (24 GB)
- **Disk:** 49 GB available on `/root/gpufree-data`
- **OS:** Linux 5.15.0-176-generic, x86_64

## 5. Install Commands Actually Run

```bash
# 5a. Create venv
uv venv .venv --python 3.13

# 5b. Install pip/setuptools/wheel into venv
uv pip install --python .venv/bin/python pip setuptools wheel

# 5c. Install verl-omni Python deps (pulls torch + CUDA deps)
uv pip install --python .venv/bin/python -r repos/verl-omni/requirements.txt

# 5d. Install test deps
uv pip install --python .venv/bin/python -r repos/verl-omni/requirements-test.txt

# 5e. Install verl from pinned source commit (NOT PyPI 0.7.1 — missing disaggregation module)
uv pip install --python .venv/bin/python git+https://github.com/verl-project/verl.git@b1e4c6279fcd85d0ab44ddecd3d0d175c5212f52

# 5f. Install verl-omni editable
uv pip install --python .venv/bin/python -e repos/verl-omni

# 5g. verl_omni import required vllm-omni → vllm chain; installed vllm-omni common deps
uv pip install --python .venv/bin/python -r repos/vllm-omni/requirements/common.txt

# 5h. Install vllm (heavy, ~2.5GB including CUDA kernels)
uv pip install --python .venv/bin/python vllm==0.20.2

# 5i. Install vllm-omni from pinned commit
uv pip install --python .venv/bin/python "vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git@c7178d89bb7a70817f239febc84c3b21a714dae7"
```

## 6. Import Sanity Results

```
OK import verl     → .venv/lib/python3.13/site-packages/verl/__init__.py
OK import verl_omni → repos/verl-omni/verl_omni/__init__.py
OK import vllm     → .venv/lib/python3.13/site-packages/vllm/__init__.py
OK import vllm_omni → repos/vllm-omni/vllm_omni/__init__.py
```

PyTorch CUDA: `cuda_available=True`, device_count=1, device_name="NVIDIA GeForce RTX 4090"

## 7. Lightweight Tests Discovered

**On main branch (67 tests, all pass):**
- `tests/pipelines/test_diffusion_model_base_on_cpu.py` — 3 tests
- `tests/trainer/diffusion/test_diffusion_core_algos_on_cpu.py` — 10 tests
- `tests/trainer/diffusion/test_diffusion_metric_utils_on_cpu.py` — 17 tests
- `tests/trainer/diffusion/test_diffusion_registry_on_cpu.py` — 22 tests
- `tests/workers/config/test_diffusion_config_on_cpu.py` — 12 tests
- `tests/utils/test_padding_on_cpu.py` — 3 tests

**On PR #60 branch (17 tests, all pass):**
- `tests/agent_loop/test_diffusion_agent_loop_seed_on_cpu.py` — 17 tests covering:
  - `_derive_rollout_seed` pure helper properties (uniqueness, determinism, cross-step variation, int64 bounds)
  - RNG-driven initial latent determinism, diversity within step, cross-step variation
  - SDE trajectory determinism and diversity
  - Validation vs training seed independence
  - Enable/disable contract (`_maybe_per_rollout_seeds`)
  - TP rank bit-identical noise, DP rank disjoint noise

**Skipped (requires model weights):**
- `tests/agent_loop/test_diffusion_agent_loop.py` — needs `/root/models/tiny-random/Qwen-Image`

## 8. Lightweight Tests Run and Results

| Test Suite | Branch | Tests | Result |
|------------|--------|-------|--------|
| PR #60 seed tests | pr-60-deterministic-seeding | 17 | ALL PASSED |
| CPU diffusion tests | main | 67 | ALL PASSED |
| Agent loop integration | main | 1 | ERROR (missing model, expected) |

## 9. Failures / Blockers

**No blockers for CPU seed-contract work.** The environment is fully functional for:

- Importing `verl_omni`, `verl`, `vllm`, `vllm_omni`
- Running the PR #60 CPU seed test suite
- Running all existing `_on_cpu` test suites
- Inspecting config files, trainer code, agent loop code

**Known caveats:**
- `numpy<2.0.0` constraint from verl-omni was overridden by vllm deps (numpy 2.4.6 installed); existing CPU tests pass regardless
- `diffusers` was upgraded from 0.37.1 (verl-omni) to 0.38.0 (vllm-omni common.txt); no observed breakage
- vllm-omni from PYTHONPATH shows `Failed to import version from _version.py` warning (cosmetic, from local source repo not being built)

## 10. Environment Readiness

| Capability | Status |
|------------|--------|
| CPU seed derivation unit tests | READY |
| Trainer → agent loop sampling param inspection | READY |
| GPU rollout smoke later | READY (needs vLLM server + model weights) |
| Full GRPO training | NOT READY (needs Qwen-Image weights, data, multi-GPU or longer 4090 runs) |
