"""Device handling shared by the PyTorch retrievers."""

import gc
from contextlib import AbstractContextManager, nullcontext

import torch


def resolve_device(name: str | None = None) -> torch.device:
    """The named device, or CUDA when available and the CPU otherwise."""
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def autocast(device: torch.device, fp16: bool) -> AbstractContextManager:
    """FP16 autocast on CUDA. The CPU always computes in float32."""
    if fp16 and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work, without which a timer only measures its submission."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_vram_bytes(device: torch.device) -> int:
    """Peak bytes in live tensors since the last reset. Excludes the CUDA context and cache."""
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0


def release_cuda_memory() -> None:
    """Return freed memory to the driver. Callers must drop their references first."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
