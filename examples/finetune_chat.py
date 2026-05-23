"""Example: Fine-tune MiMo-7B for chat/instruction following."""

from mimo_finetune import MiMoTrainer, QLoRAConfig, DataConfig, TrainingConfig


def main():
    """Fine-tune MiMo-7B on ShareGPT for general chat capabilities using QLoRA."""

    # Configure QLoRA for memory-efficient training
    qlora_config = QLoRAConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        load_in_4bit=True,
        bnb_4bit_compute_dtype="bfloat16",
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    # Configure dataset - ShareGPT conversations
    data_config = DataConfig(
        dataset_path="Open-Orca/ShareGPT_Vicuna_unfiltered",
        format="sharegpt",
        max_seq_length=2048,
        conversations_field="conversations",
        system_message="You are a helpful, harmless, and honest AI assistant.",
        eval_size=0.05,
        packing=False,
    )

    # Training configuration - conservative for QLoRA
    training_config = TrainingConfig(
        output_dir="outputs/mimo-7b-chat-qlora",
        num_train_epochs=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=500,
        eval_steps=500,
        optim="paged_adamw_8bit",
        report_to="wandb",
    )

    # Create trainer with QLoRA
    trainer = MiMoTrainer(
        model_name="xiaomi/MiMo-7B",
        method="qlora",
        qlora_config=qlora_config,
        data_config=data_config,
        training_config=training_config,
    )

    # Train
    metrics = trainer.train()
    print(f"Training complete! Final metrics: {metrics}")

    # Export to GGUF for local deployment
    from mimo_finetune.core.config import ExportConfig
    trainer.export(ExportConfig(
        export_format="gguf",
        output_dir="outputs/mimo-7b-chat-gguf",
        gguf_quantization="q4_k_m",
    ))


if __name__ == "__main__":
    main()
