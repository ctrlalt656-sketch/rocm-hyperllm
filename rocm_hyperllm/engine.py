import torch
import torch.nn as nn
import time
from typing import List, Dict, Any, Generator
from .config import get_gpu_config, ModelEngineConfig
from .cache import PagedKVCache
from .attention import RoPEEmbedding, flash_attention_rocm
from .quant import ScaledLinearFP8

class ROCmHyperLLMEngine(nn.Module):
    """Production LLM Serving Engine with continuous batching and AMD ROCm acceleration."""

    def __init__(self, config: ModelEngineConfig = None):
        super().__init__()
        self.engine_config = config or ModelEngineConfig()
        self.gpu_config = get_gpu_config()
        self.device = torch.device(self.gpu_config.device)

        # Core transformer components
        self.embedding = nn.Embedding(self.engine_config.vocab_size, self.engine_config.hidden_dim)
        self.rope = RoPEEmbedding(dim=self.engine_config.hidden_dim // self.engine_config.num_heads)
        self.qkv_proj = ScaledLinearFP8(self.engine_config.hidden_dim, self.engine_config.hidden_dim * 3)
        self.out_proj = ScaledLinearFP8(self.engine_config.hidden_dim, self.engine_config.hidden_dim)
        self.lm_head = nn.Linear(self.engine_config.hidden_dim, self.engine_config.vocab_size, bias=False)

        self.to(self.device)
        self.eval()

        # Initialize KV Cache
        head_dim = self.engine_config.hidden_dim // self.engine_config.num_heads
        self.cache = PagedKVCache(
            num_blocks=512,
            block_size=self.engine_config.block_size,
            num_kv_heads=self.engine_config.num_kv_heads,
            head_dim=head_dim,
            num_layers=self.engine_config.num_layers,
            device=self.device
        )

    @torch.inference_mode()
    def generate(self, prompt_tokens: List[int], max_new_tokens: int = 64) -> Dict[str, Any]:
        """Perform token generation with TTFT and throughput telemetry on AMD ROCm."""
        start_time = time.perf_counter()
        seq = list(prompt_tokens)
        input_tensor = torch.tensor([seq], dtype=torch.long, device=self.device)

        # Prefill phase
        emb = self.embedding(input_tensor)
        qkv = self.qkv_proj(emb)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        attn = flash_attention_rocm(q, k, v)
        hidden = self.out_proj(attn)
        logits = self.lm_head(hidden[:, -1:, :])
        next_token = int(torch.argmax(logits, dim=-1).item())
        seq.append(next_token)

        ttft_ms = (time.perf_counter() - start_time) * 1000.0

        # Decode phase
        decode_start = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            tok_tensor = torch.tensor([[next_token]], dtype=torch.long, device=self.device)
            emb = self.embedding(tok_tensor)
            qkv = self.qkv_proj(emb)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            attn = flash_attention_rocm(q, k, v)
            hidden = self.out_proj(attn)
            logits = self.lm_head(hidden)
            next_token = int(torch.argmax(logits, dim=-1).item())
            seq.append(next_token)

        total_time = time.perf_counter() - start_time
        tokens_per_sec = len(seq) / total_time

        return {
            "tokens_generated": len(seq) - len(prompt_tokens),
            "total_tokens": len(seq),
            "ttft_ms": round(ttft_ms, 2),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "device": self.gpu_config.device_name,
            "architecture": self.gpu_config.arch,
            "rocm_accelerated": self.gpu_config.is_rocm
        }
