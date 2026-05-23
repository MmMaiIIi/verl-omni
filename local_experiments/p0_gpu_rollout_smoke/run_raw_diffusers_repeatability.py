#!/usr/bin/env python3
"""Phase 3A: Raw Diffusers repeatability baseline.

Generates two images with identical prompt/seed/config, recreating the
torch.Generator between runs. Compares raw array outputs, not PNG bytes.
"""

import hashlib
import json
import os
import time
import sys

import torch
import diffusers
import transformers
import accelerate

# ---------------------------------------------------------------------------
# Fixed config
# ---------------------------------------------------------------------------
MODEL_ID = "/root/gpufree-data/models/Qwen/Qwen-Image"  # local path
LOCAL_FILES_ONLY = True
PROMPT = "A small red cube on a white table, studio lighting, sharp focus."
NEGATIVE_PROMPT = " "
SEED = 1234
NUM_INFERENCE_STEPS = 8
WIDTH = 512
HEIGHT = 512
DTYPE = torch.bfloat16
DEVICE = "cuda"
OUTPUT_DIR = os.path.join(
    os.environ.get("VERL_OMNI_DETERMINISM_HOME", "/root/gpufree-data/verl_omni_determinism"),
    "experiments/p0_gpu_rollout_smoke",
)

RAW_OUT = os.path.join(OUTPUT_DIR, "outputs/raw_diffusers")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
os.makedirs(RAW_OUT, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Environment metadata
# ---------------------------------------------------------------------------
env_info = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "diffusers": diffusers.__version__,
    "transformers": transformers.__version__,
    "accelerate": accelerate.__version__,
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "gpu_memory_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0,
    "driver": torch.cuda.get_device_properties(0).name if torch.cuda.is_available() else "",
    "model_id": MODEL_ID,
    "seed": SEED,
    "width": WIDTH,
    "height": HEIGHT,
    "num_inference_steps": NUM_INFERENCE_STEPS,
    "dtype": str(DTYPE),
    "device": DEVICE,
    "prompt": PROMPT,
    "negative_prompt": NEGATIVE_PROMPT,
}
with open(os.path.join(RAW_OUT, "env.json"), "w") as f:
    json.dump(env_info, f, indent=2, default=str)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def array_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()

def png_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    if a.shape != b.shape:
        return {"max_abs_diff": None, "mean_abs_diff": None, "mse": None, "error": "shape mismatch"}
    diff = (a.float() - b.float()).abs()
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "mse": float((diff ** 2).mean()),
        "shape": list(a.shape),
        "dtype": str(a.dtype),
    }

def run_generation(pipe, seed: int):
    """Run one generation with a fresh generator. Returns (image, tensor, wall_s)."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.time()
    output = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=NUM_INFERENCE_STEPS,
        width=WIDTH,
        height=HEIGHT,
        generator=generator,
        output_type="pt",  # raw tensor
    )
    elapsed = time.time() - t0
    image_tensor = output.images[0]  # [C, H, W] in [0, 1] or [-1, 1] range
    image_pil = output.images[0] if output.images[0].ndim == 3 else output.images[0][0]
    return image_tensor, elapsed

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=== Phase 3A: Raw Diffusers Repeatability ===")
    print(f"Model: {MODEL_ID}")
    print(f"Device: {DEVICE}, dtype: {DTYPE}")

    # --- Load model ---
    print("\n[1/5] Loading pipeline...")
    t0 = time.time()
    pipe = diffusers.DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        local_files_only=LOCAL_FILES_ONLY,
    )
    # Model is 54 GB (transformer 38 GB), won't fit on 24 GB 4090.
    # Stay on CPU for inference.
    pipe = pipe.to("cpu")
    load_time = time.time() - t0

    # Get peak memory after loading
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    print(f"  Pipeline loaded in {load_time:.1f}s")
    print(f"  VRAM used after load: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # --- Run A ---
    print("\n[2/5] Running generation A (seed={})...".format(SEED))
    tensor_a, time_a = run_generation(pipe, SEED)
    peak_mem_a = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print(f"  Done in {time_a:.1f}s, peak VRAM: {peak_mem_a:.2f} GB, shape={tensor_a.shape}, dtype={tensor_a.dtype}")
    print(f"  Range: [{float(tensor_a.min()):.4f}, {float(tensor_a.max()):.4f}]")

    # --- Run B (fresh generator, same seed) ---
    print("\n[3/5] Running generation B (seed={})...".format(SEED))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tensor_b, time_b = run_generation(pipe, SEED)
    peak_mem_b = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print(f"  Done in {time_b:.1f}s, peak VRAM: {peak_mem_b:.2f} GB, shape={tensor_b.shape}, dtype={tensor_b.dtype}")
    print(f"  Range: [{float(tensor_b.min()):.4f}, {float(tensor_b.max()):.4f}]")

    # --- Compare ---
    print("\n[4/5] Comparing outputs...")
    metrics = compare(tensor_a, tensor_b)
    sha_a = array_sha256(tensor_a)
    sha_b = array_sha256(tensor_b)
    metrics["array_sha256_a"] = sha_a
    metrics["array_sha256_b"] = sha_b
    metrics["arrays_identical"] = sha_a == sha_b
    metrics["time_a_s"] = round(time_a, 3)
    metrics["time_b_s"] = round(time_b, 3)
    metrics["load_time_s"] = round(load_time, 1)
    metrics["peak_vram_a_gb"] = round(peak_mem_a, 2)
    metrics["peak_vram_b_gb"] = round(peak_mem_b, 2)

    # Save images as PNG for visual inspection
    from torchvision.transforms.functional import to_pil_image
    # Diffusers output may need normalization
    img_a = tensor_a
    img_b = tensor_b
    # Clamp to [0,1] for saving
    img_a_clamped = img_a.clamp(0, 1)
    img_b_clamped = img_b.clamp(0, 1)

    path_a = os.path.join(RAW_OUT, "run_a.png")
    path_b = os.path.join(RAW_OUT, "run_b.png")
    if img_a_clamped.shape[0] == 3:
        to_pil_image(img_a_clamped.cpu()).save(path_a)
        to_pil_image(img_b_clamped.cpu()).save(path_b)
    else:
        to_pil_image(img_a_clamped[0].cpu()).save(path_a)
        to_pil_image(img_b_clamped[0].cpu()).save(path_b)

    metrics["png_sha256_a"] = png_sha256(path_a)
    metrics["png_sha256_b"] = png_sha256(path_b)

    print(f"  max_abs_diff: {metrics['max_abs_diff']}")
    print(f"  mean_abs_diff: {metrics['mean_abs_diff']}")
    print(f"  mse: {metrics['mse']}")
    print(f"  arrays_identical: {metrics['arrays_identical']}")

    # --- Classification ---
    if metrics["arrays_identical"]:
        repeatability = "EXACT_REPEAT"
        print("\n[5/5] Result: EXACT_REPEAT — outputs are bit-identical.")
    elif metrics.get("max_abs_diff", 1.0) < 1e-4:
        repeatability = "NEAR_REPEAT"
        print("\n[5/5] Result: NEAR_REPEAT — outputs are very close (diff < 1e-4).")
    else:
        repeatability = "NOT_REPEAT"
        print("\n[5/5] Result: NOT_REPEAT — outputs differ significantly.")

    metrics["repeatability"] = repeatability
    metrics["env"] = env_info

    with open(os.path.join(RAW_OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # Write summary.json at top level
    summary = {
        "phase": "3A_raw_diffusers",
        "repeatability": repeatability,
        "arrays_identical": metrics["arrays_identical"],
        "max_abs_diff": metrics["max_abs_diff"],
        "mean_abs_diff": metrics["mean_abs_diff"],
        "mse": metrics["mse"],
        "wall_time_s": round(time_a + time_b + load_time, 1),
        "peak_vram_gb": round(max(peak_mem_a, peak_mem_b), 2),
        "model_id": MODEL_ID,
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    with open(os.path.join(OUTPUT_DIR, "raw_diffusers_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if repeatability == "NOT_REPEAT":
        sys.exit(2)
    return 0

if __name__ == "__main__":
    sys.exit(main())
