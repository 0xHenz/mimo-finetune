"""Model merging utilities for exporting fine-tuned models."""

import logging
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mimo_finetune.core.config import ExportConfig

logger = logging.getLogger(__name__)


def merge_and_export(
    model=None,
    tokenizer=None,
    adapter_path: Optional[str] = None,
    base_model_path: Optional[str] = None,
    export_config: Optional[ExportConfig] = None,
):
    """Merge LoRA adapters with base model and export.

    Args:
        model: Optional pre-loaded model (if already in memory).
        tokenizer: Optional pre-loaded tokenizer.
        adapter_path: Path to the PEFT adapter directory.
        base_model_path: Path to the base model.
        export_config: Export configuration.
    """
    config = export_config or ExportConfig()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if model is None and adapter_path:
        model, tokenizer = _load_and_merge(adapter_path, base_model_path)
    elif model is not None and hasattr(model, "merge_and_unload") and config.merge_and_unload:
        logger.info("Merging adapter weights into base model...")
        model = model.merge_and_unload()

    if model is None:
        raise ValueError("No model provided and no adapter_path specified")

    # Export based on format
    if config.export_format == "merged":
        _save_merged(model, tokenizer, output_dir)
    elif config.export_format == "gguf":
        from mimo_finetune.export.gguf import export_to_gguf

        _save_merged(model, tokenizer, output_dir / "merged")
        export_to_gguf(
            model_path=str(output_dir / "merged"),
            output_path=str(output_dir),
            quantization=config.gguf_quantization,
        )
    elif config.export_format == "gptq":
        from mimo_finetune.export.quantize import quantize_gptq

        quantize_gptq(model, tokenizer, str(output_dir))
    elif config.export_format == "awq":
        from mimo_finetune.export.quantize import quantize_awq

        quantize_awq(model, tokenizer, str(output_dir))
    else:
        raise ValueError(f"Unknown export format: {config.export_format}")

    # Push to hub if configured
    if config.push_to_hub and config.hub_model_id:
        _push_to_hub(model, tokenizer, config.hub_model_id)

    logger.info(f"Model exported to {output_dir}")


def _load_and_merge(adapter_path: str, base_model_path: Optional[str] = None):
    """Load adapter and merge with base model."""
    from peft import PeftModel, PeftConfig

    # Determine base model path from adapter config
    if base_model_path is None:
        peft_config = PeftConfig.from_pretrained(adapter_path)
        base_model_path = peft_config.base_model_name_or_path

    logger.info(f"Loading base model: {base_model_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )

    logger.info(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    logger.info("Merging adapter weights...")
    model = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)

    return model, tokenizer


def _save_merged(model, tokenizer, output_dir: Path):
    """Save merged model and tokenizer."""
    logger.info(f"Saving merged model to {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Merged model saved successfully")


def _push_to_hub(model, tokenizer, hub_model_id: str):
    """Push model to HuggingFace Hub."""
    logger.info(f"Pushing model to hub: {hub_model_id}")
    model.push_to_hub(hub_model_id, safe_serialization=True)
    tokenizer.push_to_hub(hub_model_id)
    logger.info(f"Model pushed to https://huggingface.co/{hub_model_id}")
