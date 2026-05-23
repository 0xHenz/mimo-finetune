"""Model export script for MiMo fine-tuned models."""

import argparse
import logging
import sys

from mimo_finetune.core.config import ExportConfig
from mimo_finetune.export.merge import merge_and_export

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Export MiMo fine-tuned models")
    parser.add_argument(
        "--adapter_path", type=str, required=True, help="Path to PEFT adapter"
    )
    parser.add_argument(
        "--base_model", type=str, default=None, help="Base model path (auto-detected from adapter)"
    )
    parser.add_argument(
        "--export_format",
        type=str,
        choices=["merged", "gguf", "gptq", "awq"],
        default="merged",
        help="Export format",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--gguf_quant",
        type=str,
        default="q4_k_m",
        help="GGUF quantization type (default: q4_k_m)",
    )
    parser.add_argument(
        "--push_to_hub", action="store_true", help="Push to HuggingFace Hub"
    )
    parser.add_argument(
        "--hub_model_id", type=str, default=None, help="HuggingFace Hub model ID"
    )
    args = parser.parse_args()

    export_config = ExportConfig(
        export_format=args.export_format,
        output_dir=args.output_dir,
        gguf_quantization=args.gguf_quant,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )

    logger.info(f"Exporting model: {args.adapter_path}")
    logger.info(f"Format: {args.export_format}")
    logger.info(f"Output: {args.output_dir}")

    merge_and_export(
        adapter_path=args.adapter_path,
        base_model_path=args.base_model,
        export_config=export_config,
    )

    logger.info("Export complete!")


if __name__ == "__main__":
    main()
