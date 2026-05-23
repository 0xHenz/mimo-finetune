"""Dataset loading and preparation for MiMo fine-tuning."""

import logging
from typing import Optional

from datasets import load_dataset

from mimo_finetune.core.config import DataConfig
from mimo_finetune.data.formatting import format_dataset
from mimo_finetune.data.templates import get_template

logger = logging.getLogger(__name__)


def load_and_prepare_dataset(data_config: DataConfig, tokenizer):
    """Load and prepare dataset for training.

    Args:
        data_config: Dataset configuration.
        tokenizer: The tokenizer for formatting.

    Returns:
        Tuple of (train_dataset, eval_dataset).
    """
    logger.info(f"Loading dataset: {data_config.dataset_path}")

    # Load dataset
    load_kwargs = {
        "path": data_config.dataset_path,
        "streaming": data_config.streaming,
    }
    if data_config.dataset_name:
        load_kwargs["name"] = data_config.dataset_name

    dataset = load_dataset(**load_kwargs)

    # Get the training split
    if isinstance(dataset, dict):
        train_data = dataset.get(data_config.dataset_split, dataset.get("train"))
        eval_data = dataset.get(data_config.eval_split) if data_config.eval_split else None
    else:
        train_data = dataset
        eval_data = None

    # Create eval split if not provided
    if eval_data is None and data_config.eval_size > 0 and not data_config.streaming:
        split = train_data.train_test_split(test_size=data_config.eval_size, seed=42)
        train_data = split["train"]
        eval_data = split["test"]
        logger.info(f"Created eval split: {len(eval_data)} samples")

    # Get formatting template
    template = get_template(data_config.format, data_config.template)

    # Format dataset
    train_data = format_dataset(
        train_data,
        data_config=data_config,
        tokenizer=tokenizer,
        template=template,
    )

    if eval_data is not None:
        eval_data = format_dataset(
            eval_data,
            data_config=data_config,
            tokenizer=tokenizer,
            template=template,
        )

    logger.info(f"Training samples: {len(train_data) if not data_config.streaming else 'streaming'}")
    return train_data, eval_data


def load_local_dataset(
    path: str,
    format: str = "jsonl",
    split: Optional[str] = None,
):
    """Load a local dataset file.

    Args:
        path: Path to the dataset file.
        format: File format (jsonl, json, csv, parquet).
        split: Optional split name.

    Returns:
        HuggingFace Dataset object.
    """
    format_map = {
        "jsonl": "json",
        "json": "json",
        "csv": "csv",
        "parquet": "parquet",
    }

    data_format = format_map.get(format, format)
    dataset = load_dataset(data_format, data_files=path, split=split or "train")
    logger.info(f"Loaded local dataset: {len(dataset)} samples from {path}")
    return dataset
