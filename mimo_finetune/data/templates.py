"""Chat templates for different instruction formats."""

from typing import Callable, Optional

# MiMo chat template
MIMO_CHAT_TEMPLATE = """<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{instruction}{input_text}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""

MIMO_SYSTEM_DEFAULT = "You are a helpful AI assistant developed by Xiaomi."

ALPACA_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}"""

ALPACA_NO_INPUT_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}"""


def get_template(format: str, template_name: Optional[str] = None) -> Callable:
    """Get the formatting template function.

    Args:
        format: Format type (alpaca, sharegpt, custom).
        template_name: Optional specific template name.

    Returns:
        Callable that formats examples into text.
    """
    if template_name == "mimo" or (template_name is None and format != "custom"):
        return mimo_template
    elif template_name == "alpaca":
        return alpaca_template
    elif template_name == "chatml":
        return chatml_template

    return mimo_template


def mimo_template(
    instruction: str = "",
    input: str = "",
    output: str = "",
    system: Optional[str] = None,
    messages: Optional[list] = None,
    **kwargs,
) -> str:
    """Format using MiMo's ChatML-style template.

    Args:
        instruction: The instruction text.
        input: Optional input context.
        output: The expected output.
        system: Optional system message.
        messages: Optional list of message dicts for multi-turn.

    Returns:
        Formatted text string.
    """
    if messages:
        return _format_messages_chatml(messages)

    sys_msg = system or MIMO_SYSTEM_DEFAULT
    input_text = f"\n{input}" if input else ""

    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{instruction}{input_text}<|im_end|>\n"
        f"<|im_start|>assistant\n{output}<|im_end|>"
    )


def alpaca_template(
    instruction: str = "",
    input: str = "",
    output: str = "",
    system: Optional[str] = None,
    **kwargs,
) -> str:
    """Format using Alpaca template.

    Args:
        instruction: The instruction text.
        input: Optional input context.
        output: The expected output.
        system: Unused for Alpaca format.

    Returns:
        Formatted text string.
    """
    if input:
        return ALPACA_TEMPLATE.format(
            instruction=instruction,
            input_text=input,
            output=output,
        )
    return ALPACA_NO_INPUT_TEMPLATE.format(
        instruction=instruction,
        output=output,
    )


def chatml_template(
    instruction: str = "",
    input: str = "",
    output: str = "",
    system: Optional[str] = None,
    messages: Optional[list] = None,
    **kwargs,
) -> str:
    """Format using ChatML template.

    Args:
        instruction: The instruction text.
        input: Optional input context.
        output: The expected output.
        system: Optional system message.
        messages: Optional list of message dicts.

    Returns:
        Formatted text string.
    """
    if messages:
        return _format_messages_chatml(messages)

    return mimo_template(instruction=instruction, input=input, output=output, system=system)


def _format_messages_chatml(messages: list) -> str:
    """Format a list of messages into ChatML format."""
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(parts)
