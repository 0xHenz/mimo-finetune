"""Dataset formatting utilities for different instruction formats."""

import logging
from typing import Callable, Optional

from mimo_finetune.core.config import DataConfig

logger = logging.getLogger(__name__)


def format_dataset(dataset, data_config: DataConfig, tokenizer, template: Callable):
    """Format dataset using the specified template.

    Args:
        dataset: HuggingFace dataset to format.
        data_config: Data configuration.
        tokenizer: Tokenizer for text processing.
        template: Formatting function to apply.

    Returns:
        Formatted dataset with 'text' column.
    """
    format_fn = _get_format_function(data_config, tokenizer, template)

    formatted = dataset.map(
        format_fn,
        num_proc=data_config.num_proc,
        remove_columns=dataset.column_names,
        desc="Formatting dataset",
    )

    # Filter out empty or too-long sequences
    if not data_config.streaming:
        initial_len = len(formatted)
        formatted = formatted.filter(
            lambda x: len(x["text"]) > 0,
            num_proc=data_config.num_proc,
        )
        if len(formatted) < initial_len:
            logger.warning(
                f"Filtered {initial_len - len(formatted)} empty samples"
            )

    return formatted


def _get_format_function(data_config: DataConfig, tokenizer, template: Callable):
    """Get the appropriate formatting function based on data format."""

    def format_fn(example):
        if data_config.format == "alpaca":
            text = _format_alpaca(example, data_config, template)
        elif data_config.format == "sharegpt":
            text = _format_sharegpt(example, data_config, tokenizer, template)
        elif data_config.format == "custom":
            text = _format_custom(example, data_config, template)
        else:
            text = example.get(data_config.text_field, "")

        return {"text": text}

    return format_fn


def _format_alpaca(example: dict, data_config: DataConfig, template: Callable) -> str:
    """Format an Alpaca-style example."""
    instruction = example.get(data_config.instruction_field, "")
    input_text = example.get(data_config.input_field, "")
    output = example.get(data_config.output_field, "")

    return template(
        instruction=instruction,
        input=input_text,
        output=output,
        system=data_config.system_message,
    )


def _format_sharegpt(
    example: dict, data_config: DataConfig, tokenizer, template: Callable
) -> str:
    """Format a ShareGPT-style multi-turn conversation."""
    conversations = example.get(data_config.conversations_field, [])

    messages = []
    if data_config.system_message:
        messages.append({"role": "system", "content": data_config.system_message})

    for turn in conversations:
        role = turn.get("from", turn.get("role", ""))
        content = turn.get("value", turn.get("content", ""))

        # Normalize role names
        role_map = {
            "human": "user",
            "gpt": "assistant",
            "system": "system",
            "user": "user",
            "assistant": "assistant",
        }
        normalized_role = role_map.get(role, role)
        messages.append({"role": normalized_role, "content": content})

    # Use tokenizer's chat template if available
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    return template(messages=messages)


def _format_custom(example: dict, data_config: DataConfig, template: Callable) -> str:
    """Format using a custom template."""
    return template(**example)
