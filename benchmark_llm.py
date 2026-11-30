#!/usr/bin/env python3
"""
AMD Instinct & ROCm LLM Serving Throughput Benchmark
Measures TTFT (Time To First Token), Inter-Token Latency, and Throughput (Tokens/s).
"""

import time
import torch
from rocm_hyperllm.engine import ROCmHyperLLMEngine
from rocm_hyperllm.config import get_gpu_config

def run_benchmark():
    gpu = get_gpu_config()
    print("=" * 70)
    print(" ROCm-HyperLLM: Inference & Serving Benchmark")
    print(f" Accelerator: {gpu.device_name}")
    print(f" Architecture: {gpu.arch}")
    print(f" AMD ROCm Native: {gpu.is_rocm}")
    print(f" vRAM Budget: {gpu.total_memory_gb} GB")
    print("=" * 70)

    engine = ROCmHyperLLMEngine()
    prompt_lengths = [128, 512, 1024]
    gen_tokens = 64

    print(f"{'Prompt Len':<12} | {'New Tokens':<12} | {'TTFT (ms)':<15} | {'Tokens/Sec':<15}")
    print("-" * 70)

    for plen in prompt_lengths:
        dummy_prompt = [int(i % 30000) for i in range(plen)]
        # Warmup
        _ = engine.generate(dummy_prompt[:32], max_new_tokens=8)

        # Timed test
        res = engine.generate(dummy_prompt, max_new_tokens=gen_tokens)
        print(f"{plen:<12} | {gen_tokens:<12} | {res['ttft_ms']:<15.2f} | {res['tokens_per_sec']:<15.2f}")

    print("=" * 70)

if __name__ == "__main__":
    run_benchmark()
