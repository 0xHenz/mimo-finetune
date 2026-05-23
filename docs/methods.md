# Fine-Tuning Methods

## Overview

MiMo Fine-Tune supports three fine-tuning methods, each with different trade-offs between quality, speed, and memory usage.

## LoRA (Low-Rank Adaptation)

LoRA freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer. This dramatically reduces the number of trainable parameters.

**How it works:**
- For a weight matrix W ∈ R^(d×k), LoRA adds a low-rank decomposition: W + ΔW = W + BA
- B ∈ R^(d×r) and A ∈ R^(r×k), where r << min(d, k)
- Only A and B are trained, reducing parameters by orders of magnitude

**Recommended settings for MiMo-7B:**
- Rank (r): 64 for most tasks, 128 for complex reasoning
- Alpha: 2× rank (128 for r=64)
- Target modules: All attention + MLP projections
- Dropout: 0.05

**Advantages:**
- Fast training (2-3x faster than full FT)
- Low memory (16-24GB VRAM)
- Small adapter files (~100-300MB)
- Easy to swap between tasks

## QLoRA (Quantized LoRA)

QLoRA combines 4-bit quantization with LoRA for extreme memory efficiency.

**How it works:**
- Base model loaded in 4-bit NormalFloat (NF4) quantization
- LoRA adapters trained in bfloat16 on top of quantized model
- Double quantization reduces memory further

**Recommended settings for MiMo-7B:**
- Rank (r): 32 (lower than LoRA due to memory constraints)
- Quantization: NF4 with double quantization
- Compute dtype: bfloat16
- Optimizer: paged_adamw_8bit

**Advantages:**
- Minimal memory (8-12GB VRAM)
- Near-LoRA quality
- Accessible on consumer GPUs

**Trade-offs:**
- Slightly slower than LoRA (quantization overhead)
- Marginally lower quality than full-precision LoRA

## Full Fine-Tuning

Updates all model parameters for maximum quality.

**Recommended settings for MiMo-7B:**
- Learning rate: 2e-5 (10x lower than LoRA)
- Batch size: 1 per device with high gradient accumulation
- DeepSpeed ZeRO Stage 2 or 3
- Gradient checkpointing required

**Advantages:**
- Highest quality results
- No architectural constraints
- Best for domain adaptation

**Trade-offs:**
- High memory (80GB+ VRAM)
- Slow training
- Risk of catastrophic forgetting
- Large model files

## Method Selection Guide

| Scenario | Recommended Method |
|----------|-------------------|
| Single GPU, quick iteration | LoRA |
| Consumer GPU (8-12GB) | QLoRA |
| Maximum quality, multi-GPU | Full FT |
| Task-specific adaptation | LoRA |
| Domain pre-training | Full FT |
| Production deployment | LoRA → merge |
