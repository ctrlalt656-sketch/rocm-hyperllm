# ROCm-HyperLLM: High-Throughput LLM Serving Engine for AMD Instinct GPUs

ROCm-HyperLLM is an open-source, high-throughput inference and serving engine built specifically to maximize token generation performance on AMD ROCm and Instinct GPUs (MI210, MI250, MI300X).

## Highlights
- **Paged KV-Cache Manager**: Minimizes GPU memory fragmentation during long-context batch serving.
- **FlashAttention-HIP Integration**: Direct dispatch to AMD ROCm FlashAttention kernels for accelerated prefill and decode stages.
- **Continuous Batching Scheduler**: Eliminates static padding overhead by dynamically interleaving incoming prompt requests.
- **OpenAI Compatible API**: Drop-in replacement with `/v1/chat/completions` and `/v1/models` endpoints.
- **Quantization Support**: Architectural hooks for FP8 and INT8 matrix operations utilizing AMD CDNA Matrix Cores.

## Architecture Pipeline
```
               +--------------------------------------------+
               |     Client Requests (/v1/chat/completions) |
               +---------------------+----------------------+
                                     |
                                     v
               +--------------------------------------------+
               |       Continuous Batching Scheduler        |
               +---------------------+----------------------+
                                     |
                     +---------------+---------------+
                     |                               |
                     v                               v
      +-----------------------------+ +-----------------------------+
      |       Paged KV-Cache        | |     FlashAttention-HIP      |
      |   (Non-contiguous blocks)   | |      Kernel Execution       |
      +--------------+--------------+ +--------------+--------------+
                     |                               |
                     +---------------+---------------+
                                     |
                                     v
               +--------------------------------------------+
               |           AMD Instinct Accelerator         |
               |     (MI300X / MI250 / CDNA Architecture)   |
               +---------------------+----------------------+
                                     |
                                     v
               +--------------------------------------------+
               |       High-Throughput Token Stream         |
               +--------------------------------------------+
```

## Quick Start

### Installation
```bash
git clone https://github.com/ctrlalt656-sketch/rocm-hyperllm.git
cd rocm-hyperllm
pip install -r requirements.txt
pip install -e .
```

### Running Hardware & Throughput Benchmarks
```bash
python benchmark_llm.py
```

### Starting the Serving Server
```bash
rocm-hyperllm serve --host 0.0.0.0 --port 8000
```

### API Request Example
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rocm-hyperllm-7b",
    "messages": [{"role": "user", "content": "Explain matrix multiplication on AMD ROCm."}],
    "max_tokens": 128
  }'
```

## Docker Container Deployment
```bash
docker compose up -d
```

## License
MIT License. Created by ctrlalt656-sketch.
