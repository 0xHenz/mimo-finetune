"""Configuration dataclasses for MiMo fine-tuning."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning."""

    r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    modules_to_save: Optional[list[str]] = None

    def to_peft_config(self):
        """Convert to PEFT LoraConfig."""
        from peft import LoraConfig as PeftLoraConfig, TaskType

        task_type_map = {
            "CAUSAL_LM": TaskType.CAUSAL_LM,
            "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
        }

        return PeftLoraConfig(
            r=self.r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=self.target_modules,
            bias=self.bias,
            task_type=task_type_map.get(self.task_type, TaskType.CAUSAL_LM),
            modules_to_save=self.modules_to_save,
        )


@dataclass
class QLoRAConfig(LoRAConfig):
    """Configuration for QLoRA (4-bit quantized LoRA) fine-tuning."""

    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    def to_bnb_config(self):
        """Convert to BitsAndBytesConfig."""
        import torch
        from transformers import BitsAndBytesConfig

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }

        return BitsAndBytesConfig(
            load_in_4bit=self.load_in_4bit,
            bnb_4bit_compute_dtype=dtype_map.get(self.bnb_4bit_compute_dtype, torch.bfloat16),
            bnb_4bit_quant_type=self.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=self.bnb_4bit_use_double_quant,
        )


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    output_dir: str = "outputs/mimo-7b-lora"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0
    bf16: bool = True
    fp16: bool = False
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    save_total_limit: int = 3
    dataloader_num_workers: int = 4
    group_by_length: bool = True
    report_to: str = "wandb"
    seed: int = 42
    gradient_checkpointing: bool = True
    optim: str = "adamw_torch"
    max_steps: int = -1
    deepspeed: Optional[str] = None
    fsdp: Optional[str] = None

    def to_training_arguments(self):
        """Convert to HuggingFace TrainingArguments."""
        from transformers import TrainingArguments

        return TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.num_train_epochs,
            per_device_train_batch_size=self.per_device_train_batch_size,
            per_device_eval_batch_size=self.per_device_eval_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            lr_scheduler_type=self.lr_scheduler_type,
            max_grad_norm=self.max_grad_norm,
            bf16=self.bf16,
            fp16=self.fp16,
            logging_steps=self.logging_steps,
            save_steps=self.save_steps,
            eval_steps=self.eval_steps,
            save_total_limit=self.save_total_limit,
            dataloader_num_workers=self.dataloader_num_workers,
            group_by_length=self.group_by_length,
            report_to=self.report_to,
            seed=self.seed,
            gradient_checkpointing=self.gradient_checkpointing,
            optim=self.optim,
            max_steps=self.max_steps,
            deepspeed=self.deepspeed,
            fsdp=self.fsdp,
            evaluation_strategy="steps" if self.eval_steps > 0 else "no",
            save_strategy="steps",
            load_best_model_at_end=True,
            remove_unused_columns=False,
        )


@dataclass
class DataConfig:
    """Dataset configuration."""

    dataset_path: str = ""
    dataset_name: Optional[str] = None
    dataset_split: str = "train"
    eval_split: Optional[str] = None
    eval_size: float = 0.05
    format: str = "alpaca"  # alpaca, sharegpt, custom
    max_seq_length: int = 2048
    packing: bool = False
    template: Optional[str] = None
    text_field: str = "text"
    instruction_field: str = "instruction"
    input_field: str = "input"
    output_field: str = "output"
    conversations_field: str = "conversations"
    system_message: Optional[str] = None
    num_proc: int = 4
    streaming: bool = False


@dataclass
class EvalConfig:
    """Evaluation configuration."""

    benchmarks: list[str] = field(default_factory=lambda: ["gsm8k"])
    num_samples: int = -1  # -1 for all
    batch_size: int = 8
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    num_return_sequences: int = 1


@dataclass
class ExportConfig:
    """Model export configuration."""

    export_format: str = "merged"  # merged, gguf, gptq, awq
    output_dir: str = "outputs/exported"
    gguf_quantization: str = "q4_k_m"
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
    merge_and_unload: bool = True
