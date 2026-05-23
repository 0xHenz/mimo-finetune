"""Model serving script using vLLM or HuggingFace."""

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Serve MiMo fine-tuned models")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["vllm", "hf", "tgi"],
        default="vllm",
        help="Serving backend",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    parser.add_argument("--max_model_len", type=int, default=4096, help="Max sequence length")
    parser.add_argument("--tensor_parallel", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9, help="GPU memory usage")
    args = parser.parse_args()

    if args.backend == "vllm":
        _serve_vllm(args)
    elif args.backend == "hf":
        _serve_hf(args)
    elif args.backend == "tgi":
        _serve_tgi(args)


def _serve_vllm(args):
    """Serve model using vLLM."""
    try:
        from vllm import LLM, SamplingParams
        from vllm.entrypoints.openai.api_server import run_server
    except ImportError:
        logger.error("vLLM not installed. Install with: pip install vllm")
        sys.exit(1)

    logger.info(f"Starting vLLM server with model: {args.model_path}")
    logger.info(f"Endpoint: http://{args.host}:{args.port}")

    import subprocess
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model_path,
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--tensor-parallel-size", str(args.tensor_parallel),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--trust-remote-code",
    ]
    subprocess.run(cmd)


def _serve_hf(args):
    """Serve model using HuggingFace + FastAPI."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from fastapi import FastAPI
        from pydantic import BaseModel
        import uvicorn
    except ImportError as e:
        logger.error(f"Missing dependency: {e}. Install with: pip install fastapi uvicorn")
        sys.exit(1)

    app = FastAPI(title="MiMo Model Server")

    logger.info(f"Loading model: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    class GenerateRequest(BaseModel):
        prompt: str
        max_new_tokens: int = 512
        temperature: float = 0.7
        top_p: float = 0.9

    class GenerateResponse(BaseModel):
        text: str
        tokens_generated: int

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(request: GenerateRequest):
        inputs = tokenizer(request.prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature if request.temperature > 0 else None,
                top_p=request.top_p if request.temperature > 0 else None,
                do_sample=request.temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
            )
        response_text = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return GenerateResponse(
            text=response_text,
            tokens_generated=outputs.shape[1] - inputs["input_ids"].shape[1],
        )

    @app.get("/health")
    async def health():
        return {"status": "healthy", "model": args.model_path}

    logger.info(f"Starting HF server at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


def _serve_tgi(args):
    """Serve model using Text Generation Inference (Docker)."""
    import subprocess

    logger.info("Starting TGI container...")
    cmd = [
        "docker", "run", "--gpus", "all",
        "-p", f"{args.port}:80",
        "-v", f"{args.model_path}:/model",
        "ghcr.io/huggingface/text-generation-inference:latest",
        "--model-id", "/model",
        "--max-total-tokens", str(args.max_model_len),
        "--num-shard", str(args.tensor_parallel),
    ]
    logger.info(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd)


if __name__ == "__main__":
    main()
