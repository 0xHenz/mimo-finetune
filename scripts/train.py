"""Training script for MiMo fine-tuning."""

import argparse
import logging
import sys

from mimo_finetune.core.trainer import MiMoTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune MiMo models")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["lora", "qlora", "full"],
        default=None,
        help="Override fine-tuning method from config",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory from config",
    )
    args = parser.parse_args()

    logger.info(f"Loading configuration from: {args.config}")
    trainer = MiMoTrainer.from_yaml(args.config)

    if args.method:
        trainer.method = args.method
    if args.output_dir:
        trainer.training_config.output_dir = args.output_dir
    if args.resume:
        trainer.resume_from_checkpoint = args.resume

    logger.info("Starting training pipeline...")
    metrics = trainer.train()

    logger.info("Training complete!")
    logger.info(f"Final metrics: {metrics}")


if __name__ == "__main__":
    main()
