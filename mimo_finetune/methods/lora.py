"""LoRA fine-tuning method for MiMo models."""

import logging

from peft import get_peft_model, prepare_model_for_kbit_training

from mimo_finetune.core.config import LoRAConfig

logger = logging.getLogger(__name__)


def setup_lora(model, lora_config: LoRAConfig):
    """Apply LoRA adapters to the model.

    Args:
        model: The base model to apply LoRA to.
        lora_config: LoRA configuration parameters.

    Returns:
        Model with LoRA adapters applied.
    """
    logger.info(f"Applying LoRA: r={lora_config.r}, alpha={lora_config.lora_alpha}")
    logger.info(f"Target modules: {lora_config.target_modules}")

    peft_config = lora_config.to_peft_config()
    model = get_peft_model(model, peft_config)

    logger.info("LoRA adapters applied successfully")
    return model


def get_mimo_lora_config(
    rank: int = 64,
    alpha: int = 128,
    dropout: float = 0.05,
    include_embeddings: bool = False,
) -> LoRAConfig:
    """Get optimized LoRA config for MiMo architecture.

    Args:
        rank: LoRA rank (higher = more parameters, better quality).
        alpha: LoRA alpha scaling factor (typically 2x rank).
        dropout: Dropout probability for LoRA layers.
        include_embeddings: Whether to include embedding layers.

    Returns:
        LoRAConfig optimized for MiMo models.
    """
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    modules_to_save = None
    if include_embeddings:
        modules_to_save = ["embed_tokens", "lm_head"]

    return LoRAConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
        modules_to_save=modules_to_save,
    )
