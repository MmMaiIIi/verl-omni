#!/usr/bin/env python3
"""P0 Phase 3: Real diffusers final-image repeatability smoke.
Uses SD v1.5 checkpoint from modelscope as GPU-fit fallback (Qwen-Image blocked by VRAM).
"""

import hashlib
import json
import os
import sys
import time

import torch

# Monkey-patch for transformers 5.9.0 / diffusers 0.38.0 CLIP compatibility
from transformers import CLIPTextModel
if not hasattr(CLIPTextModel, 'text_model'):
    CLIPTextModel.text_model = property(lambda self: self)

from diffusers import StableDiffusionPipeline
from torchvision.transforms.functional import to_pil_image

# ---------------------------------------------------------------------------
CKPT = "/root/gpufree-data/verl_omni_determinism/.cache/modelscope/AI-ModelScope/stable-diffusion-v1-5/v1-5-pruned-emaonly.safetensors"
PROMPT = "A small red cube on a white table, studio lighting, sharp focus."
NEG_PROMPT = ""
SEED = 1234
STEPS = 8
W, H = 512, 512
DTYPE = torch.float16
DEVICE = "cuda"

OUT = "/root/gpufree-data/verl_omni_determinism/experiments/p0_gpu_rollout_smoke/outputs/fallback"
LOG = "/root/gpufree-data/verl_omni_determinism/experiments/p0_gpu_rollout_smoke/logs"
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(OUT, "group_diversity"), exist_ok=True)
os.makedirs(LOG, exist_ok=True)

# ---------------------------------------------------------------------------
def array_hash(t):
    return hashlib.sha256(t.detach().cpu().float().numpy().tobytes()).hexdigest()

def compare(a, b):
    diff = (a.float() - b.float()).abs()
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "mse": float((diff ** 2).mean()),
    }

def generate(pipe, seed):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = pipe(prompt=PROMPT, negative_prompt=NEG_PROMPT, num_inference_steps=STEPS,
               width=W, height=H, generator=gen, output_type="pt")
    elapsed = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    img = out.images[0]
    return img, elapsed, peak_vram

# ---------------------------------------------------------------------------
def main():
    print("=== P0 Phase 3: Real Diffusers Fallback Repeatability ===")
    print(f"Model: runwayml/stable-diffusion-v1-5 (from single file)")
    print(f"Device: {DEVICE}, dtype: {DTYPE}, seed: {SEED}")

    # Load
    print("\n[1/4] Loading pipeline...")
    t0 = time.time()
    pipe = StableDiffusionPipeline.from_single_file(
        CKPT, torch_dtype=torch.float32,
        safety_checker=None, load_safety_checker=False, requires_safety_checker=False,
    )
    pipe = pipe.to(dtype=DTYPE, device=DEVICE)
    load_time = time.time() - t0
    vram_loaded = torch.cuda.memory_allocated() / 1e9
    print(f"  Loaded in {load_time:.1f}s, VRAM: {vram_loaded:.2f} GB")

    # Run A
    print(f"\n[2/4] Run A (seed={SEED})...")
    img_a, time_a, peak_a = generate(pipe, SEED)
    print(f"  {time_a:.1f}s, peak VRAM: {peak_a:.2f} GB, shape={list(img_a.shape)}")

    # Run B
    print(f"\n[3/4] Run B (seed={SEED})...")
    img_b, time_b, peak_b = generate(pipe, SEED)
    print(f"  {time_b:.1f}s, peak VRAM: {peak_b:.2f} GB, shape={list(img_b.shape)}")

    # Compare
    metrics = compare(img_a, img_b)
    metrics["array_hash_a"] = array_hash(img_a)
    metrics["array_hash_b"] = array_hash(img_b)
    metrics["identical"] = metrics["array_hash_a"] == metrics["array_hash_b"]
    metrics["time_a_s"] = round(time_a, 1)
    metrics["time_b_s"] = round(time_b, 1)
    metrics["load_time_s"] = round(load_time, 1)
    metrics["peak_vram_a_gb"] = round(peak_a, 2)
    metrics["peak_vram_b_gb"] = round(peak_b, 2)
    metrics["vram_loaded_gb"] = round(vram_loaded, 2)

    label = "EXACT_REPEAT" if metrics["identical"] else ("NEAR_REPEAT" if metrics["max_abs_diff"] < 1e-4 else "NOT_REPEAT")
    print(f"  max_abs_diff={metrics['max_abs_diff']:.2e} identical={metrics['identical']} → {label}")

    # Save images
    for name, img in [("run_a", img_a), ("run_b", img_b)]:
        to_pil_image(img.clamp(0, 1).cpu()).save(os.path.join(OUT, f"{name}.png"))

    # Group diversity
    print(f"\n[4/4] Group diversity (n=4)...")
    div_hashes = []
    for i in range(4):
        s = SEED + i
        img, _, _ = generate(pipe, s)
        h = array_hash(img)
        div_hashes.append(h)
        to_pil_image(img.clamp(0, 1).cpu()).save(os.path.join(OUT, "group_diversity", f"seed_{s}.png"))
        print(f"  seed={s} hash={h[:16]}...")
    all_unique = len(set(div_hashes)) == 4
    print(f"  {'PASS' if all_unique else 'FAIL'}: {len(set(div_hashes))}/4 unique")

    # Save all results
    results = {
        "same_seed": {**metrics, "result": label},
        "group_diversity": {"seeds": [SEED+i for i in range(4)], "hashes": div_hashes, "all_unique": all_unique},
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                "model": "runwayml/stable-diffusion-v1-5 (from_single_file)", "seed": SEED,
                "steps": STEPS, "size": f"{W}x{H}", "dtype": str(DTYPE)},
    }
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    summary = {
        "phase": "3_fallback_diffusers",
        "qwen_image_status": "BLOCKED_BY_VRAM (38 GB transformer > 24 GB 4090)",
        "fallback_model": "runwayml/stable-diffusion-v1-5",
        "same_seed_repeatability": label,
        "arrays_identical": metrics["identical"],
        "max_abs_diff": metrics["max_abs_diff"],
        "group_diversity": "PASS" if all_unique else "FAIL",
        "wall_time_s": round(load_time + time_a + time_b, 1),
        "peak_vram_gb": round(max(peak_a, peak_b), 2),
    }
    smry_path = "/root/gpufree-data/verl_omni_determinism/experiments/p0_gpu_rollout_smoke/summary.json"
    with open(smry_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== FINAL: {label} | Group diversity: {'PASS' if all_unique else 'FAIL'} | VRAM: {max(peak_a,peak_b):.1f} GB ===")
    return 0 if (metrics["identical"] and all_unique) else (1 if metrics["identical"] else 2)

if __name__ == "__main__":
    sys.exit(main())
