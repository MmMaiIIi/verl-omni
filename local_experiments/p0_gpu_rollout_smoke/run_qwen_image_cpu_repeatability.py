#!/usr/bin/env python3
"""P0 Phase 3: Qwen-Image CPU repeatability smoke.

Qwen-Image weights are 54 GB (transformer 38 GB) — too large for 24 GB 4090.
Runs inference on CPU to produce real diffusers pipeline final image output
and verify seed repeatability contract. Will be slow but produces real evidence.
"""

import hashlib, json, os, sys, time
import torch
from diffusers import DiffusionPipeline

MODEL = "/root/gpufree-data/models/Qwen/Qwen-Image"
PROMPT = "A small red cube on a white table, studio lighting, sharp focus."
NEG_PROMPT = " "
SEED = 1234
STEPS = 4  # minimal for CPU feasibility
W, H = 256, 256  # minimal resolution
DTYPE = torch.float32  # CPU requires float32

OUT = "/root/gpufree-data/verl_omni_determinism/experiments/p0_gpu_rollout_smoke/outputs/fallback"
LOG = "/root/gpufree-data/verl_omni_determinism/experiments/p0_gpu_rollout_smoke/logs"
os.makedirs(os.path.join(OUT, "group_diversity"), exist_ok=True)
os.makedirs(LOG, exist_ok=True)

def array_hash(t): return hashlib.sha256(t.detach().float().numpy().tobytes()).hexdigest()

def main():
    print("=== P0 Phase 3: Qwen-Image CPU Repeatability ===")
    print(f"Resolution: {W}x{H}, Steps: {STEPS}, Device: CPU")

    t0 = time.time()
    pipe = DiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float32, local_files_only=True)
    pipe = pipe.to("cpu")
    print(f"Loaded in {time.time()-t0:.0f}s")

    # Run A
    print(f"\nRun A (seed={SEED})...")
    t0 = time.time()
    gen_a = torch.Generator(device="cpu").manual_seed(SEED)
    out_a = pipe(prompt=PROMPT, negative_prompt=NEG_PROMPT, num_inference_steps=STEPS,
                 width=W, height=H, generator=gen_a, output_type="pt")
    img_a = out_a.images[0]
    time_a = time.time() - t0
    print(f"  {time_a:.0f}s, shape={list(img_a.shape)}")

    # Run B
    print(f"\nRun B (seed={SEED})...")
    t0 = time.time()
    gen_b = torch.Generator(device="cpu").manual_seed(SEED)
    out_b = pipe(prompt=PROMPT, negative_prompt=NEG_PROMPT, num_inference_steps=STEPS,
                 width=W, height=H, generator=gen_b, output_type="pt")
    img_b = out_b.images[0]
    time_b = time.time() - t0
    print(f"  {time_b:.0f}s, shape={list(img_b.shape)}")

    # Compare
    diff = (img_a.float() - img_b.float()).abs()
    metrics = {
        "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
        "mse": float((diff**2).mean()), "array_hash_a": array_hash(img_a),
        "array_hash_b": array_hash(img_b),
    }
    metrics["identical"] = metrics["array_hash_a"] == metrics["array_hash_b"]
    label = "EXACT_REPEAT" if metrics["identical"] else ("NEAR_REPEAT" if metrics["max_abs_diff"] < 1e-4 else "NOT_REPEAT")
    print(f"  max_diff={metrics['max_abs_diff']:.2e} identical={metrics['identical']} → {label}")

    # Group diversity
    print("\nGroup diversity (n=2, seeds=1234,1235)...")
    div_hashes = []
    for s in [1234, 1235]:
        gen = torch.Generator(device="cpu").manual_seed(s)
        out = pipe(prompt=PROMPT, negative_prompt=NEG_PROMPT, num_inference_steps=STEPS,
                   width=W, height=H, generator=gen, output_type="pt")
        h = array_hash(out.images[0])
        div_hashes.append(h)
        print(f"  seed={s} hash={h[:16]}...")
    all_unique = len(set(div_hashes)) == 2
    print(f"  {'PASS' if all_unique else 'FAIL'}: {len(set(div_hashes))}/2 unique")

    # Save
    results = {
        "same_seed": {**metrics, "result": label},
        "group_diversity": {"all_unique": all_unique, "hashes": div_hashes},
        "qwen_image_status": "CPU_ONLY (38 GB transformer > 24 GB VRAM)",
        "config": {"seed": SEED, "steps": STEPS, "size": f"{W}x{H}", "device": "cpu"},
    }
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    summary = {
        "phase": "3_qwen_image_cpu",
        "same_seed_repeatability": label,
        "arrays_identical": metrics["identical"],
        "group_diversity": "PASS" if all_unique else "FAIL",
        "wall_time_s": round(time_a + time_b),
        "qwen_image_status": "BLOCKED_BY_VRAM_CPU_FALLBACK",
    }
    with open("/root/gpufree-data/verl_omni_determinism/experiments/p0_gpu_rollout_smoke/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== FINAL: {label} | Group: {'PASS' if all_unique else 'FAIL'} ===")
    return 0 if (metrics["identical"] and all_unique) else 1

if __name__ == "__main__":
    sys.exit(main())
