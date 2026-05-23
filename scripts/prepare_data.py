"""Dataset preparation script for MiMo fine-tuning."""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Prepare datasets for MiMo fine-tuning")
    parser.add_argument("--input", type=str, required=True, help="Input dataset path")
    parser.add_argument(
        "--format",
        type=str,
        choices=["alpaca", "sharegpt", "custom", "raw"],
        default="alpaca",
        help="Input format",
    )
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--max_samples", type=int, default=-1, help="Max samples to process")
    parser.add_argument("--val_split", type=float, default=0.05, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle dataset")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading dataset from: {args.input}")
    logger.info(f"Format: {args.format}")

    # Load input data
    input_path = Path(args.input)
    if input_path.suffix == ".jsonl":
        data = _load_jsonl(input_path)
    elif input_path.suffix == ".json":
        data = _load_json(input_path)
    else:
        # Try loading from HuggingFace datasets
        from datasets import load_dataset
        dataset = load_dataset(args.input, split="train")
        data = list(dataset)

    logger.info(f"Loaded {len(data)} samples")

    # Limit samples
    if args.max_samples > 0:
        data = data[:args.max_samples]
        logger.info(f"Limited to {len(data)} samples")

    # Shuffle
    if args.shuffle:
        import random
        random.seed(args.seed)
        random.shuffle(data)

    # Validate and convert format
    data = _validate_and_convert(data, args.format)

    # Split into train/val
    split_idx = int(len(data) * (1 - args.val_split))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    # Save
    _save_jsonl(train_data, output_dir / "train.jsonl")
    _save_jsonl(val_data, output_dir / "val.jsonl")

    # Save metadata
    metadata = {
        "source": args.input,
        "format": args.format,
        "total_samples": len(data),
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "seed": args.seed,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved {len(train_data)} train samples to {output_dir / 'train.jsonl'}")
    logger.info(f"Saved {len(val_data)} val samples to {output_dir / 'val.jsonl'}")


def _load_jsonl(path: Path) -> list:
    data = []
    with open(path) as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def _load_json(path: Path) -> list:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    raise ValueError("JSON file must contain a list of examples")


def _validate_and_convert(data: list, format: str) -> list:
    """Validate and normalize dataset format."""
    validated = []
    skipped = 0

    for item in data:
        if format == "alpaca":
            if "instruction" not in item:
                skipped += 1
                continue
            validated.append({
                "instruction": item.get("instruction", ""),
                "input": item.get("input", ""),
                "output": item.get("output", ""),
            })
        elif format == "sharegpt":
            conversations = item.get("conversations", item.get("messages", []))
            if not conversations:
                skipped += 1
                continue
            validated.append({"conversations": conversations})
        elif format == "custom":
            validated.append(item)
        elif format == "raw":
            text = item.get("text", item.get("content", ""))
            if not text:
                skipped += 1
                continue
            validated.append({"text": text})

    if skipped > 0:
        logger.warning(f"Skipped {skipped} invalid samples")

    return validated


def _save_jsonl(data: list, path: Path):
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
