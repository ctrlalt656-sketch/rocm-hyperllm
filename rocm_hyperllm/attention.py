import torch
import torch.nn as nn
import math

class RoPEEmbedding(nn.Module):
    """Rotary Position Embedding optimized for vector operations on AMD ROCm."""

    def __init__(self, dim: int, max_seq_len: int = 8192, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, seq_len: int):
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(2)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(2)

        def rotate_half(x):
            x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
            return torch.cat((-x2, x1), dim=-1)

        q_rot = (q * cos) + (rotate_half(q) * sin)
        k_rot = (k * cos) + (rotate_half(k) * sin)
        return q_rot, k_rot

def flash_attention_rocm(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float = None
) -> torch.Tensor:
    """FlashAttention kernel execution wrapper targeting AMD HIP backend."""
    if scale is None:
        scale = 1.0 / math.sqrt(query.size(-1))

    # PyTorch scaled_dot_product_attention automatically dispatches to FlashAttention on ROCm
    return torch.nn.functional.scaled_dot_product_attention(
        query, key, value, scale=scale, is_causal=True
    )
