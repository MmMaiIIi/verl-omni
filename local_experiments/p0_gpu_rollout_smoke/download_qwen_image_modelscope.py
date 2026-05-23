"""Download Qwen/Qwen-Image from ModelScope to local path."""

import os
import sys

os.environ.setdefault(
    "MODELSCOPE_CACHE",
    "/root/gpufree-data/verl_omni_determinism/.cache/modelscope",
)

from modelscope import snapshot_download

MODEL_ID = "qwen/Qwen-Image"
TARGET_DIR = "/root/gpufree-data/models/Qwen/Qwen-Image"

print(f"Downloading {MODEL_ID} to {TARGET_DIR}")
print("Model is ~60 GB — this may take 30-60 minutes.")

try:
    path = snapshot_download(
        model_id=MODEL_ID,
        local_dir=TARGET_DIR,
    )
    print("Downloaded to:", path)
    sys.exit(0)
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
