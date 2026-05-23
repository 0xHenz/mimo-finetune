# Deployment Guide

## Overview

After fine-tuning, deploy your MiMo model using one of several serving backends.

## Model Export

### Merge LoRA Adapters

```bash
python scripts/export_model.py \
    --adapter_path outputs/mimo-7b-lora \
    --export_format merged \
    --output_dir outputs/mimo-7b-merged
```

### Export to GGUF (llama.cpp)

```bash
python scripts/export_model.py \
    --adapter_path outputs/mimo-7b-lora \
    --export_format gguf \
    --gguf_quant q4_k_m \
    --output_dir outputs/mimo-7b-gguf
```

### Quantize with GPTQ

```bash
python scripts/export_model.py \
    --adapter_path outputs/mimo-7b-lora \
    --export_format gptq \
    --output_dir outputs/mimo-7b-gptq
```

## Serving Options

### vLLM (Recommended for Production)

```bash
# Serve merged model
python scripts/serve.py \
    --model_path outputs/mimo-7b-merged \
    --backend vllm \
    --port 8000 \
    --tensor_parallel 1

# OpenAI-compatible API available at http://localhost:8000
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "mimo-7b", "prompt": "Solve: 2x + 3 = 7", "max_tokens": 256}'
```

### HuggingFace + FastAPI

```bash
python scripts/serve.py \
    --model_path outputs/mimo-7b-merged \
    --backend hf \
    --port 8000
```

### Text Generation Inference (TGI)

```bash
python scripts/serve.py \
    --model_path outputs/mimo-7b-merged \
    --backend tgi \
    --port 8000
```

### llama.cpp (Local/Edge)

```bash
# After GGUF export
./llama.cpp/llama-server \
    -m outputs/mimo-7b-gguf/model-q4_k_m.gguf \
    --host 0.0.0.0 \
    --port 8080 \
    -c 4096 \
    -ngl 99
```

## Docker Deployment

```dockerfile
FROM nvidia/cuda:12.1-runtime-ubuntu22.04

RUN pip install vllm

COPY outputs/mimo-7b-merged /model

CMD ["python", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "/model", "--host", "0.0.0.0", "--port", "8000"]
```

## Push to HuggingFace Hub

```bash
python scripts/export_model.py \
    --adapter_path outputs/mimo-7b-lora \
    --export_format merged \
    --output_dir outputs/mimo-7b-merged \
    --push_to_hub \
    --hub_model_id your-username/mimo-7b-math
```

## Performance Tips

1. **vLLM**: Use tensor parallelism for multi-GPU, set `--gpu-memory-utilization 0.9`
2. **GGUF**: Use `q4_k_m` for best quality/size balance, `q5_k_m` for higher quality
3. **Batching**: Enable continuous batching in vLLM for high throughput
4. **KV Cache**: Set appropriate `--max-model-len` to manage memory
