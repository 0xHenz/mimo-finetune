"""Core trainer module for MiMo fine-tuning."""

import logging
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mimo_finetune.core.callbacks import MiMoCallback, SavePeftModelCallback
from mimo_finetune.core.config import (
    DataConfig,
    ExportConfig,
    LoRAConfig,
    QLoRAConfig,
    TrainingConfig,
)
from mimo_finetune.data.dataset import load_and_prepare_dataset
from mimo_finetune.methods.full import setup_full_finetuning
from mimo_finetune.methods.lora import setup_lora
from mimo_finetune.methods.qlora import setup_qlora

logger = logging.getLogger(__name__)

MIMO_MODELS = {
    "xiaomi/MiMo-7B": {"type": "mimo", "size": "7B"},
    "xiaomi/MiMo-7B-Chat": {"type": "mimo", "size": "7B"},
    "xiaomi/MiMo-7B-RL": {"type": "mimo", "size": "7B"},
}


class MiMoTrainer:
    """High-level trainer for MiMo model fine-tuning.

    Supports LoRA, QLoRA, and full fine-tuning methods with automatic
    configuration and best practices for MiMo architecture.
    """

    def __init__(
        self,
        model_name: str = "xiaomi/MiMo-7B",
        method: str = "lora",
        lora_config: Optional[LoRAConfig] = None,
        qlora_config: Optional[QLoRAConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        data_config: Optional[DataConfig] = None,
        output_dir: Optional[str] = None,
        resume_from_checkpoint: Optional[str] = None,
    ):
        self.model_name = model_name
        self.method = method
        self.lora_config = lora_config or LoRAConfig()
        self.qlora_config = qlora_config or QLoRAConfig()
        self.training_config = training_config or TrainingConfig()
        self.data_config = data_config or DataConfig()
        self.resume_from_checkpoint = resume_from_checkpoint

        if output_dir:
            self.training_config.output_dir = output_dir

        self.model = None
        self.tokenizer = None
        self.trainer = None

        logger.info(f"Initialized MiMoTrainer: model={model_name}, method={method}")

    def _load_tokenizer(self) -> AutoTokenizer:
        """Load and configure tokenizer for MiMo models."""
        logger.info(f"Loading tokenizer: {self.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right",
            use_fast=True,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return tokenizer

    def _load_model(self) -> AutoModelForCausalLM:
        """Load model with appropriate configuration based on method."""
        logger.info(f"Loading model: {self.model_name} (method={self.method})")

        model_kwargs = {
            "trust_remote_code": True,
            "use_cache": False,  # Disable for gradient checkpointing
        }

        if self.method == "qlora":
            model_kwargs["quantization_config"] = self.qlora_config.to_bnb_config()
            model_kwargs["torch_dtype"] = torch.bfloat16
        elif self.method == "lora":
            model_kwargs["torch_dtype"] = torch.bfloat16
            model_kwargs["device_map"] = "auto"
        else:  # full
            model_kwargs["torch_dtype"] = torch.bfloat16

        model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)

        if self.training_config.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        return model

    def setup(self):
        """Set up model, tokenizer, and training components."""
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()

        # Apply fine-tuning method
        if self.method == "lora":
            self.model = setup_lora(self.model, self.lora_config)
        elif self.method == "qlora":
            self.model = setup_qlora(self.model, self.qlora_config)
        elif self.method == "full":
            self.model = setup_full_finetuning(self.model)
        else:
            raise ValueError(f"Unknown method: {self.method}. Use 'lora', 'qlora', or 'full'.")

        # Log trainable parameters
        self._print_trainable_parameters()

        return self

    def _print_trainable_parameters(self):
        """Print number of trainable parameters."""
        trainable_params = 0
        all_params = 0
        for _, param in self.model.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()

        trainable_pct = 100 * trainable_params / all_params if all_params > 0 else 0
        logger.info(
            f"Trainable params: {trainable_params:,} / {all_params:,} "
            f"({trainable_pct:.2f}%)"
        )

    def train(self):
        """Run the full training pipeline."""
        if self.model is None:
            self.setup()

        # Prepare dataset
        logger.info("Preparing dataset...")
        train_dataset, eval_dataset = load_and_prepare_dataset(
            self.data_config, self.tokenizer
        )

        # Set up training arguments
        training_args = self.training_config.to_training_arguments()

        # Create callbacks
        callbacks = [MiMoCallback()]
        if self.method in ("lora", "qlora"):
            callbacks.append(SavePeftModelCallback())

        # Initialize HuggingFace Trainer
        from trl import SFTTrainer

        trainer_kwargs = {
            "model": self.model,
            "args": training_args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "tokenizer": self.tokenizer,
            "callbacks": callbacks,
            "max_seq_length": self.data_config.max_seq_length,
            "packing": self.data_config.packing,
        }

        self.trainer = SFTTrainer(**trainer_kwargs)

        # Train
        logger.info("Starting training...")
        train_result = self.trainer.train(
            resume_from_checkpoint=self.resume_from_checkpoint
        )

        # Save final model
        logger.info(f"Saving model to {self.training_config.output_dir}")
        self.trainer.save_model()
        self.tokenizer.save_pretrained(self.training_config.output_dir)

        # Log metrics
        metrics = train_result.metrics
        self.trainer.log_metrics("train", metrics)
        self.trainer.save_metrics("train", metrics)
        self.trainer.save_state()

        logger.info("Training complete!")
        return metrics

    def evaluate(self, eval_dataset=None):
        """Run evaluation on the model."""
        if self.trainer is None:
            raise RuntimeError("Must call train() or setup trainer before evaluate()")

        metrics = self.trainer.evaluate(eval_dataset=eval_dataset)
        self.trainer.log_metrics("eval", metrics)
        return metrics

    def export(self, export_config: Optional[ExportConfig] = None):
        """Export the fine-tuned model."""
        from mimo_finetune.export.merge import merge_and_export

        config = export_config or ExportConfig()
        merge_and_export(
            model=self.model,
            tokenizer=self.tokenizer,
            adapter_path=self.training_config.output_dir,
            export_config=config,
        )

    @classmethod
    def from_yaml(cls, config_path: str) -> "MiMoTrainer":
        """Create trainer from a YAML configuration file."""
        import yaml

        with open(config_path) as f:
            config = yaml.safe_load(f)

        model_name = config.get("model_name", "xiaomi/MiMo-7B")
        method = config.get("method", "lora")

        lora_config = LoRAConfig(**config.get("lora", {})) if "lora" in config else None
        qlora_config = QLoRAConfig(**config.get("qlora", {})) if "qlora" in config else None
        training_config = (
            TrainingConfig(**config.get("training", {})) if "training" in config else None
        )
        data_config = DataConfig(**config.get("data", {})) if "data" in config else None

        return cls(
            model_name=model_name,
            method=method,
            lora_config=lora_config,
            qlora_config=qlora_config,
            training_config=training_config,
            data_config=data_config,
        )
