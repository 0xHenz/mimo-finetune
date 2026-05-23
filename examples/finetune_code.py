"""Example: Fine-tune MiMo-7B for code generation."""

from mimo_finetune import MiMoTrainer, LoRAConfig, DataConfig, TrainingConfig


def main():
    """Fine-tune MiMo-7B on CodeAlpaca for improved code generation."""

    # Configure LoRA for code tasks
    lora_config = LoRAConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    # Configure dataset - CodeAlpaca
    data_config = DataConfig(
        dataset_path="sahil2801/CodeAlpaca-20k",
        format="alpaca",
        max_seq_length=2048,
        instruction_field="instruction",
        input_field="input",
        output_field="output",
        system_message=(
            "You are an expert programmer. Write clean, efficient, "
            "and well-documented code."
        ),
        eval_size=0.1,
    )

    # Training configuration
    training_config = TrainingConfig(
        output_dir="outputs/mimo-7b-code-lora",
        num_train_epochs=5,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=100,
        eval_steps=100,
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

    # Evaluate on HumanEval
    from mimo_finetune.evaluation.evaluate import evaluate_model
    results = evaluate_model(
        model_path="xiaomi/MiMo-7B",
        benchmark="humaneval",
        adapter_path="outputs/mimo-7b-code-lora",
    )
    print(f"HumanEval pass@1: {results['pass@1']:.4f}")


if __name__ == "__main__":
    main()
