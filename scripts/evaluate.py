"""Evaluation script for MiMo fine-tuned models."""

import argparse
import json
import logging
import sys

from mimo_finetune.evaluation.evaluate import evaluate_model
from mimo_finetune.core.config import EvalConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate MiMo fine-tuned models")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument(
        "--adapter_path", type=str, default=None, help="Path to PEFT adapter (optional)"
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        nargs="+",
        default=["gsm8k"],
        choices=["gsm8k", "humaneval", "math", "mmlu"],
        help="Benchmarks to evaluate",
    )
    parser.add_argument("--num_samples", type=int, default=-1, help="Number of samples (-1 for all)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max generation tokens")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for results")
    args = parser.parse_args()

    eval_config = EvalConfig(
        benchmarks=args.benchmark,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )

    all_results = {}
    for benchmark in args.benchmark:
        logger.info(f"Running benchmark: {benchmark}")
        results = evaluate_model(
            model_path=args.model_path,
            benchmark=benchmark,
            eval_config=eval_config,
            adapter_path=args.adapter_path,
        )
        all_results[benchmark] = results
        logger.info(f"{benchmark} results: {results}")

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for benchmark, results in all_results.items():
        print(f"\n{benchmark.upper()}:")
        for key, value in results.items():
            if key != "benchmark":
                print(f"  {key}: {value}")
    print("=" * 60)

    # Save results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)
        logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
