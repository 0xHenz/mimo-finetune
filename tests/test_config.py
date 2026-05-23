"""Tests for MiMo fine-tuning configuration."""

import pytest

from mimo_finetune.core.config import (
    DataConfig,
    EvalConfig,
    ExportConfig,
    LoRAConfig,
    QLoRAConfig,
    TrainingConfig,
)


class TestLoRAConfig:
    def test_default_values(self):
        config = LoRAConfig()
        assert config.r == 64
        assert config.lora_alpha == 128
        assert config.lora_dropout == 0.05
        assert "q_proj" in config.target_modules
        assert config.bias == "none"
        assert config.task_type == "CAUSAL_LM"

    def test_custom_values(self):
        config = LoRAConfig(r=32, lora_alpha=64, lora_dropout=0.1)
        assert config.r == 32
        assert config.lora_alpha == 64
        assert config.lora_dropout == 0.1

    def test_target_modules(self):
        config = LoRAConfig()
        expected = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        assert config.target_modules == expected


class TestQLoRAConfig:
    def test_inherits_lora(self):
        config = QLoRAConfig()
        assert config.r == 64
        assert config.load_in_4bit is True

    def test_quantization_defaults(self):
        config = QLoRAConfig()
        assert config.bnb_4bit_compute_dtype == "bfloat16"
        assert config.bnb_4bit_quant_type == "nf4"
        assert config.bnb_4bit_use_double_quant is True


class TestTrainingConfig:
    def test_default_values(self):
        config = TrainingConfig()
        assert config.num_train_epochs == 3
        assert config.learning_rate == 2e-4
        assert config.bf16 is True
        assert config.gradient_checkpointing is True

    def test_output_dir(self):
        config = TrainingConfig(output_dir="my_output")
        assert config.output_dir == "my_output"


class TestDataConfig:
    def test_default_format(self):
        config = DataConfig()
        assert config.format == "alpaca"
        assert config.max_seq_length == 2048

    def test_sharegpt_config(self):
        config = DataConfig(format="sharegpt", conversations_field="messages")
        assert config.format == "sharegpt"
        assert config.conversations_field == "messages"


class TestEvalConfig:
    def test_defaults(self):
        config = EvalConfig()
        assert "gsm8k" in config.benchmarks
        assert config.temperature == 0.0


class TestExportConfig:
    def test_defaults(self):
        config = ExportConfig()
        assert config.export_format == "merged"
        assert config.gguf_quantization == "q4_k_m"
        assert config.push_to_hub is False
