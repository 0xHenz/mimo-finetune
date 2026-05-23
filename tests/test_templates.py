"""Tests for data formatting and templates."""

import pytest

from mimo_finetune.data.templates import (
    alpaca_template,
    chatml_template,
    get_template,
    mimo_template,
)


class TestMiMoTemplate:
    def test_basic_formatting(self):
        result = mimo_template(
            instruction="What is 2+2?",
            output="4",
        )
        assert "<|im_start|>user" in result
        assert "What is 2+2?" in result
        assert "<|im_start|>assistant" in result
        assert "4" in result

    def test_with_input(self):
        result = mimo_template(
            instruction="Summarize this text",
            input="The quick brown fox jumps over the lazy dog.",
            output="A fox jumps over a dog.",
        )
        assert "Summarize this text" in result
        assert "quick brown fox" in result

    def test_with_system(self):
        result = mimo_template(
            instruction="Hello",
            output="Hi!",
            system="You are a friendly bot.",
        )
        assert "You are a friendly bot." in result

    def test_with_messages(self):
        messages = [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        result = mimo_template(messages=messages)
        assert "<|im_start|>system\nBe helpful<|im_end|>" in result
        assert "<|im_start|>user\nHi<|im_end|>" in result
        assert "<|im_start|>assistant\nHello!<|im_end|>" in result


class TestAlpacaTemplate:
    def test_with_input(self):
        result = alpaca_template(
            instruction="Translate to French",
            input="Hello",
            output="Bonjour",
        )
        assert "### Instruction:" in result
        assert "### Input:" in result
        assert "### Response:" in result
        assert "Translate to French" in result

    def test_without_input(self):
        result = alpaca_template(
            instruction="Tell me a joke",
            input="",
            output="Why did the chicken...",
        )
        assert "### Instruction:" in result
        assert "### Input:" not in result
        assert "Tell me a joke" in result


class TestGetTemplate:
    def test_get_mimo_template(self):
        template = get_template("alpaca", "mimo")
        assert template == mimo_template

    def test_get_alpaca_template(self):
        template = get_template("alpaca", "alpaca")
        assert template == alpaca_template

    def test_default_template(self):
        template = get_template("alpaca")
        assert template == mimo_template
