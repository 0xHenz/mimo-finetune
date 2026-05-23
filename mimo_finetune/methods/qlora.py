"""QLoRA (4-bit quantized LoRA) fine-tuning method for MiMo models."""

import logging

from peft import get_peft_model, prepare_model_for_kbit_training

from mimo_finetune.core.config import QLoRAConfig

logger = logging.getLogger(__name__)


def setup_qlora(model, qlora_config: QLoRAConfig):
    """Apply QLoRA to a quantized model.

    The model should already be loaded with quantization config.
    This function prepares it for k-bit training and applies LoRA adapters.

    Args:
        model: The quantized base model.
        qlora_config: QLoRA configuration parameters.

    Returns:
        Model prepared for QLoRA training.
    """
    logger.info("Preparing model for QLoRA training (4-bit)")
    logger.info(f"  Quant type: {qlora_config.bnb_4bit_quant_type}")
    logger.info(f"  Compute dtype: {qlora_config.bnb_4bit_compute_dtype}")
    logger.info(f"  Double quant: {qlora_config.bnb_4bit_use_double_quant}")

    # Prepare model for k-bit training (handles gradient checkpointing compatibility)
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    # Apply LoRA adapters
    peft_config = qlora_config.to_peft_config()
    model = get_peft_model(model, peft_config)

    logger.info("QLoRA setup complete")
    return model


def get_mimo_qlora_config(
    rank: int = 32,
    alpha: int = 64,
    dropout: float = 0.05,
) -> QLoRAConfig:
    """Get optimized QLoRA config for MiMo architecture.

    Uses conservative defaults suitable for memory-constrained environments.

    Args:
        rank: LoRA rank (lower than full LoRA for memory savings).
        alpha: LoRA alpha scaling factor.
        dropout: Dropout probability.

    Returns:
        QLoRAConfig optimized for MiMo models.
    """
    return QLoRAConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
        load_in_4bit=True,
        bnb_4bit_compute_dtype="bfloat16",
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
