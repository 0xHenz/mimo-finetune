"""Full parameter fine-tuning method for MiMo models."""

import logging

logger = logging.getLogger(__name__)


def setup_full_finetuning(model):
    """Configure model for full parameter fine-tuning.

    Enables gradients for all parameters and applies optimizations
    for stable training of the full model.

    Args:
        model: The base model to fine-tune.

    Returns:
        Model configured for full fine-tuning.
    """
    logger.info("Setting up full parameter fine-tuning")

    # Ensure all parameters are trainable
    for param in model.parameters():
        param.requires_grad = True

    # Enable gradient checkpointing for memory efficiency
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")

    # Enable input embeddings gradients
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Full fine-tuning: {total_params:,} trainable parameters")

    return model


def get_full_ft_recommendations(model_size: str = "7B") -> dict:
    """Get recommended settings for full fine-tuning based on model size.

    Args:
        model_size: Model size identifier (e.g., '7B').

    Returns:
        Dictionary of recommended training settings.
    """
    recommendations = {
        "7B": {
            "learning_rate": 2e-5,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "warmup_ratio": 0.05,
            "weight_decay": 0.1,
            "max_grad_norm": 1.0,
            "bf16": True,
            "gradient_checkpointing": True,
            "optim": "adamw_torch",
            "min_vram_gb": 80,
            "recommended_gpu": "A100 80GB or 2x A6000 48GB",
            "deepspeed_stage": 2,
        },
    }

    return recommendations.get(model_size, recommendations["7B"])
