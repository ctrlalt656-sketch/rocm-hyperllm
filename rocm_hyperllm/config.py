import os
import torch
from dataclasses import dataclass

@dataclass
class AMDGPUConfig:
    device: str
    device_name: str
    is_rocm: bool
    arch: str
    total_memory_gb: float
    fp8_supported: bool
    bf16_supported: bool

@dataclass
class ModelEngineConfig:
    max_batch_size: int = 64
    max_context_length: int = 4096
    block_size: int = 16
    hidden_dim: int = 2048
    num_heads: int = 16
    num_kv_heads: int = 4
    num_layers: int = 16
    vocab_size: int = 32000

def get_gpu_config() -> AMDGPUConfig:
    """Inspect system accelerators and detect AMD Instinct / ROCm capabilities."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        has_hip = hasattr(torch.version, "hip") and torch.version.hip is not None
        is_amd = "AMD" in name or "Instinct" in name or "Radeon" in name or has_hip

        arch = "unknown"
        if "MI300" in name:
            arch = "gfx942 (CDNA3)"
        elif "MI250" in name or "MI210" in name:
            arch = "gfx90a (CDNA2)"
        elif "Radeon" in name:
            arch = "RDNA"

        props = torch.cuda.get_device_properties(0)
        total_mem = round(props.total_memory / (1024 ** 3), 2)

        return AMDGPUConfig(
            device="cuda:0",
            device_name=name,
            is_rocm=is_amd,
            arch=arch,
            total_memory_gb=total_mem,
            fp8_supported=True if "MI300" in name else False,
            bf16_supported=torch.cuda.is_bf16_supported() if hasattr(torch.cuda, "is_bf16_supported") else True
        )

    return AMDGPUConfig(
        device="cpu",
        device_name="CPU Emulation Mode",
        is_rocm=False,
        arch="x86_64",
        total_memory_gb=0.0,
        fp8_supported=False,
        bf16_supported=False
    )
