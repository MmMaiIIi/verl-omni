"""Download a GPU-fit diffusers model for repeatability smoke.

Tries models in order until one succeeds.
"""
import os
import sys

os.environ.setdefault("HF_HOME", "/root/gpufree-data/verl_omni_determinism/.cache/huggingface")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from diffusers import StableDiffusionPipeline, DiffusionPipeline

CANDIDATES = [
    ("runwayml/stable-diffusion-v1-5", "StableDiffusionPipeline"),
    ("hf-internal-testing/tiny-stable-diffusion-pipe", "DiffusionPipeline"),
]

TARGET_DIR = "/root/gpufree-data/models/sd-v1-5"

for model_id, pipe_type in CANDIDATES:
    print(f"\nTrying: {model_id}...")
    try:
        if pipe_type == "StableDiffusionPipeline":
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                cache_dir="/root/gpufree-data/verl_omni_determinism/.cache/huggingface",
            )
        else:
            pipe = DiffusionPipeline.from_pretrained(
                model_id,
                cache_dir="/root/gpufree-data/verl_omni_determinism/.cache/huggingface",
            )

        print(f"  OK: {type(pipe).__name__}")
        # Save to local path
        pipe.save_pretrained(TARGET_DIR)
        print(f"  Saved to: {TARGET_DIR}")
        sys.exit(0)
    except Exception as e:
        print(f"  FAIL: {e}")

print("\nAll candidates failed.")
sys.exit(1)
