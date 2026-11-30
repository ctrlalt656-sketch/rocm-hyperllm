from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from .engine import ROCmHyperLLMEngine
from .config import get_gpu_config

app = FastAPI(
    title="ROCm-HyperLLM Serving Engine",
    description="OpenAI-compatible LLM Serving API optimized for AMD ROCm & Instinct GPUs",
    version="0.1.0"
)

engine = ROCmHyperLLMEngine()

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "rocm-hyperllm-7b"
    messages: List[ChatMessage]
    max_tokens: int = Field(default=128, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)

@app.get("/health")
def health():
    return {"status": "ready", "engine": "rocm-hyperllm"}

@app.get("/v1/models")
def list_models():
    gpu = get_gpu_config()
    return {
        "data": [
            {
                "id": "rocm-hyperllm-7b",
                "object": "model",
                "owned_by": "amd-rocm",
                "device": gpu.device_name,
                "arch": gpu.arch
            }
        ]
    }

@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="Empty messages provided.")

    # Simple tokenizer placeholder
    prompt_text = " ".join([m.content for m in req.messages])
    tokens = [ord(c) % 32000 for c in prompt_text[:256]]
    if not tokens:
        tokens = [1]

    metrics = engine.generate(tokens, max_new_tokens=req.max_tokens)
    return {
        "id": "chatcmpl-rocm",
        "object": "chat.completion",
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"[ROCm Accelerated Output generated on {metrics['device']} at {metrics['tokens_per_sec']} tokens/sec]"
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": len(tokens),
            "completion_tokens": metrics["tokens_generated"],
            "total_tokens": metrics["total_tokens"]
        },
        "telemetry": metrics
    }
