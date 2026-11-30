import argparse
import json
from .config import get_gpu_config
from .engine import ROCmHyperLLMEngine

def main():
    parser = argparse.ArgumentParser(description="ROCm-HyperLLM Engine CLI")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("hardware", help="Display AMD GPU hardware specifications")

    gen_parser = subparsers.add_parser("generate", help="Run token generation test")
    gen_parser.add_argument("--tokens", type=int, default=64)

    serve_parser = subparsers.add_parser("serve", help="Run OpenAI-compatible API server")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "hardware":
        gpu = get_gpu_config()
        print(json.dumps(gpu.__dict__, indent=2))
    elif args.command == "generate":
        engine = ROCmHyperLLMEngine()
        dummy_prompt = [1, 250, 480, 1024, 33]
        res = engine.generate(dummy_prompt, max_new_tokens=args.tokens)
        print(json.dumps(res, indent=2))
    elif args.command == "serve":
        import uvicorn
        uvicorn.run("rocm_hyperllm.serve:app", host=args.host, port=args.port)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
