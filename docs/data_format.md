# Data Format Guide

## Supported Formats

MiMo Fine-Tune supports three primary data formats for instruction tuning.

## Alpaca Format

The simplest format for single-turn instruction-response pairs.

```json
{
    "instruction": "Solve the equation: 2x + 5 = 13",
    "input": "",
    "output": "To solve 2x + 5 = 13:\n1. Subtract 5 from both sides: 2x = 8\n2. Divide by 2: x = 4\n\nThe answer is x = 4."
}
```

**Fields:**
- `instruction` (required): The task instruction
- `input` (optional): Additional context or input
- `output` (required): Expected response

## ShareGPT Format

Multi-turn conversation format used by ShareGPT and similar datasets.

```json
{
    "conversations": [
        {"from": "human", "value": "What is machine learning?"},
        {"from": "gpt", "value": "Machine learning is a subset of AI..."},
        {"from": "human", "value": "Can you give an example?"},
        {"from": "gpt", "value": "Sure! A common example is..."}
    ]
}
```

**Role mappings:**
- `human` / `user` → user turn
- `gpt` / `assistant` → assistant turn
- `system` → system message

## Custom Format

For datasets that don't fit standard formats, use the `text` field directly:

```json
{
    "text": "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi there!<|im_end|>"
}
```

## Data Preparation

### From Local Files

```bash
python scripts/prepare_data.py \
    --input data/my_dataset.jsonl \
    --format alpaca \
    --output data/processed/ \
    --val_split 0.05 \
    --shuffle
```

### From HuggingFace Hub

```bash
python scripts/prepare_data.py \
    --input meta-math/MetaMathQA \
    --format alpaca \
    --output data/processed/ \
    --max_samples 50000
```

## Field Mapping

Configure custom field names in your YAML config:

```yaml
data:
  dataset_path: "my_dataset.jsonl"
  format: "alpaca"
  instruction_field: "query"      # Maps to 'instruction'
  input_field: "context"          # Maps to 'input'
  output_field: "response"        # Maps to 'output'
  conversations_field: "messages" # For ShareGPT format
```

## Best Practices

1. **Quality over quantity**: 10K high-quality samples often beats 100K noisy ones
2. **Consistent formatting**: Ensure all samples follow the same structure
3. **Balanced distribution**: Mix easy and hard examples
4. **Appropriate length**: Match training sequence length to expected inference length
5. **Deduplication**: Remove duplicate or near-duplicate samples
