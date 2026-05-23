"""Example: Fine-tune MiMo-7B for math reasoning."""

from mimo_finetune import MiMoTrainer, LoRAConfig, DataConfig, TrainingConfig


def main():
    """Fine-tune MiMo-7B on MetaMathQA for improved math reasoning."""

    # Configure LoRA for math tasks
    # Higher rank for complex reasoning tasks
    lora_config = LoRAConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    # Configure dataset
    data_config = DataConfig(
        dataset_path="meta-math/MetaMathQA",
        format="alpaca",
        max_seq_length=2048,
        instruction_field="query",
        output_field="response",
        system_message="You are a helpful math tutor. Solve problems step by step.",
        eval_size=0.05,
    )

    # Training configuration
    training_config = TrainingConfig(
        output_dir="outputs/mimo-7b-math-lora",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=200,
        eval_steps=200,
        report_to="wandb",
    )

    # Create trainer and run
    trainer = MiMoTrainer(
        model_name="xiaomi/MiMo-7B",
        method="lora",
        lora_config=lora_config,
        data_config=data_config,
        training_config=training_config,
    )

    # Train
    metrics = trainer.train()
    print(f"Training complete! Final metrics: {metrics}")

    # Export merged model
    from mimo_finetune.core.config import ExportConfig
    trainer.export(ExportConfig(
        export_format="merged",
        output_dir="outputs/mimo-7b-math-merged",
    ))


if __name__ == "__main__":
    main()
