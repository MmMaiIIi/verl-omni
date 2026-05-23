"""Step 6: Verify Qwen/Qwen-Image loads locally without generation."""

import torch
from diffusers import DiffusionPipeline

model_path = "/root/gpufree-data/models/Qwen/Qwen-Image"

print("Loading:", model_path)
print("cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("vram_free_GB:", (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()) / 1e9)

pipe = DiffusionPipeline.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)
print("Pipeline loaded:", type(pipe).__name__)
print("Components:", list(pipe.components.keys()))

print("Enabling CPU offload (model too large for 24 GB VRAM)...")
pipe.enable_model_cpu_offload()
print("VRAM used after offload:", torch.cuda.memory_allocated() / 1e9, "GB")
print("OK — pipeline ready for inference with CPU offload")
