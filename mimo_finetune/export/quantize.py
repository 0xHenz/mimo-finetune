"""Quantization utilities for model export."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def quantize_gptq(model, tokenizer, output_dir: str, bits: int = 4):
    """Quantize model using GPTQ.

    Args:
        model: The model to quantize.
        tokenizer: The tokenizer.
        output_dir: Output directory for quantized model.
        bits: Quantization bits (4 or 8).
    """
    try:
        from transformers import GPTQConfig
    except ImportError:
        raise ImportError("Install auto-gptq: pip install auto-gptq optimum")

    logger.info(f"Quantizing model with GPTQ ({bits}-bit)")

    quantization_config = GPTQConfig(
        bits=bits,
        dataset="c4",
        tokenizer=tokenizer,
        group_size=128,
        desc_act=True,
    )

    # Save with quantization config
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model.quantization_config = quantization_config
    model.save_pretrained(str(output_path), safe_serialization=True)
    tokenizer.save_pretrained(str(output_path))

    logger.info(f"GPTQ quantized model saved to {output_path}")


def quantize_awq(model, tokenizer, output_dir: str, bits: int = 4):
    """Quantize model using AWQ.

    Args:
        model: The model to quantize.
        tokenizer: The tokenizer.
        output_dir: Output directory for quantized model.
        bits: Quantization bits (4 or 8).
    """
    try:
        from awq import AutoAWQForCausalLM
    except ImportError:
        raise ImportError("Install autoawq: pip install autoawq")

    logger.info(f"Quantizing model with AWQ ({bits}-bit)")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": bits,
        "version": "GEMM",
    }

    # AWQ requires re-loading with their wrapper
    model.quantize(tokenizer, quant_config=quant_config)
    model.save_quantized(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    logger.info(f"AWQ quantized model saved to {output_path}")
