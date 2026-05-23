# Hardware Guide

## GPU Requirements

### LoRA Fine-Tuning

| GPU | VRAM | Batch Size | Seq Length | Notes |
|-----|------|------------|------------|-------|
| RTX 4090 | 24 GB | 4 | 2048 | Recommended consumer GPU |
| RTX 3090 | 24 GB | 4 | 2048 | Good budget option |
| A5000 | 24 GB | 4 | 2048 | Workstation option |
| A6000 | 48 GB | 8 | 4096 | Professional |
| A100 40GB | 40 GB | 8 | 4096 | Cloud/datacenter |
| A100 80GB | 80 GB | 16 | 4096 | Maximum throughput |

### QLoRA Fine-Tuning

| GPU | VRAM | Batch Size | Seq Length | Notes |
|-----|------|------------|------------|-------|
| RTX 4070 | 12 GB | 2 | 2048 | Minimum viable |
| RTX 3090 | 24 GB | 4 | 2048 | Comfortable |
| RTX 4090 | 24 GB | 4 | 4096 | Fast training |

### Full Fine-Tuning

| Setup | VRAM | Batch Size | Notes |
|-------|------|------------|-------|
| 1x A100 80GB | 80 GB | 1 | With gradient checkpointing |
| 2x A6000 48GB | 96 GB | 2 | DeepSpeed ZeRO-3 |
| 4x A100 40GB | 160 GB | 4 | DeepSpeed ZeRO-2 |
| 8x A100 80GB | 640 GB | 8 | Maximum speed |

## Memory Optimization Tips

### Reduce VRAM Usage

1. **Gradient checkpointing**: Trades compute for memory (~30% savings)
2. **Lower batch size + gradient accumulation**: Same effective batch, less memory
3. **Shorter sequence length**: Linear memory reduction
4. **QLoRA**: 4-bit quantization reduces model memory by ~4x
5. **Paged optimizers**: `paged_adamw_8bit` reduces optimizer states

### Speed Optimization

1. **Flash Attention 2**: Faster attention computation
2. **bf16 training**: Faster than fp32, better than fp16 for stability
3. **Data packing**: Fill sequences to max length, reduce padding waste
4. **Multi-GPU**: Tensor parallelism or DeepSpeed for scaling

## Cloud GPU Pricing (Approximate)

| Provider | GPU | $/hour | Recommended For |
|----------|-----|--------|-----------------|
| Lambda | A100 80GB | $1.10 | Full FT, fast LoRA |
| RunPod | A100 80GB | $1.64 | Full FT |
| RunPod | RTX 4090 | $0.44 | LoRA |
| Vast.ai | RTX 4090 | $0.30 | LoRA (budget) |
| AWS | p4d.24xlarge | $32.77 | Multi-GPU full FT |

## Estimated Training Times

### MiMo-7B + LoRA (r=64) on 40K samples

| GPU | Time (3 epochs) | Cost |
|-----|-----------------|------|
| RTX 4090 | ~4 hours | ~$1.76 |
| A100 80GB | ~2 hours | ~$2.20 |
| 2x A100 | ~1 hour | ~$2.20 |

### MiMo-7B + Full FT on 40K samples

| GPU | Time (2 epochs) | Cost |
|-----|-----------------|------|
| A100 80GB | ~12 hours | ~$13.20 |
| 4x A100 40GB | ~4 hours | ~$17.60 |
