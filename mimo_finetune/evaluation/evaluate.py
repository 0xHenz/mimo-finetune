"""Evaluation module for MiMo fine-tuned models."""

import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mimo_finetune.core.config import EvalConfig
from mimo_finetune.evaluation.metrics import compute_accuracy, compute_pass_at_k

logger = logging.getLogger(__name__)


def evaluate_model(
    model_path: str,
    benchmark: str = "gsm8k",
    eval_config: Optional[EvalConfig] = None,
    adapter_path: Optional[str] = None,
) -> dict:
    """Evaluate a fine-tuned model on a benchmark.

    Args:
        model_path: Path to the model or base model.
        benchmark: Benchmark name (gsm8k, humaneval, math, mmlu).
        eval_config: Evaluation configuration.
        adapter_path: Optional path to PEFT adapter.

    Returns:
        Dictionary of evaluation metrics.
    """
    config = eval_config or EvalConfig()
    logger.info(f"Evaluating model: {model_path} on {benchmark}")

    # Load model
    model, tokenizer = _load_eval_model(model_path, adapter_path)

    # Run benchmark
    if benchmark == "gsm8k":
        results = _evaluate_gsm8k(model, tokenizer, config)
    elif benchmark == "humaneval":
        results = _evaluate_humaneval(model, tokenizer, config)
    elif benchmark == "math":
        results = _evaluate_math(model, tokenizer, config)
    elif benchmark == "mmlu":
        results = _evaluate_mmlu(model, tokenizer, config)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    logger.info(f"Results for {benchmark}: {results}")
    return results


def _load_eval_model(model_path: str, adapter_path: Optional[str] = None):
    """Load model for evaluation."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if adapter_path:
        from peft import PeftModel

        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

    model.eval()
    return model, tokenizer


@torch.no_grad()
def _generate_responses(model, tokenizer, prompts: list[str], config: EvalConfig) -> list[str]:
    """Generate responses for a batch of prompts."""
    responses = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature if config.temperature > 0 else None,
            top_p=config.top_p if config.temperature > 0 else None,
            do_sample=config.temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
        )
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        responses.append(response)

    return responses


def _evaluate_gsm8k(model, tokenizer, config: EvalConfig) -> dict:
    """Evaluate on GSM8K math reasoning benchmark."""
    from datasets import load_dataset

    dataset = load_dataset("gsm8k", "main", split="test")
    if config.num_samples > 0:
        dataset = dataset.select(range(min(config.num_samples, len(dataset))))

    prompts = []
    references = []

    for example in dataset:
        prompt = (
            "<|im_start|>system\nYou are a helpful math assistant. "
            "Solve the problem step by step and provide the final answer after ####.<|im_end|>\n"
            f"<|im_start|>user\n{example['question']}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        prompts.append(prompt)

        # Extract numeric answer from reference
        answer = example["answer"].split("####")[-1].strip()
        references.append(answer)

    responses = _generate_responses(model, tokenizer, prompts, config)

    # Extract answers and compute accuracy
    predictions = []
    for response in responses:
        pred = _extract_gsm8k_answer(response)
        predictions.append(pred)

    accuracy = compute_accuracy(predictions, references)
    return {"benchmark": "gsm8k", "accuracy": accuracy, "num_samples": len(predictions)}


def _evaluate_humaneval(model, tokenizer, config: EvalConfig) -> dict:
    """Evaluate on HumanEval code generation benchmark."""
    from datasets import load_dataset

    dataset = load_dataset("openai_humaneval", split="test")
    if config.num_samples > 0:
        dataset = dataset.select(range(min(config.num_samples, len(dataset))))

    prompts = []
    test_cases = []

    for example in dataset:
        prompt = (
            "<|im_start|>system\nYou are an expert Python programmer. "
            "Complete the function implementation.<|im_end|>\n"
            f"<|im_start|>user\n{example['prompt']}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        prompts.append(prompt)
        test_cases.append(example["test"])

    responses = _generate_responses(model, tokenizer, prompts, config)

    # Compute pass@1
    pass_rate = compute_pass_at_k(responses, test_cases, k=1)
    return {"benchmark": "humaneval", "pass@1": pass_rate, "num_samples": len(responses)}


def _evaluate_math(model, tokenizer, config: EvalConfig) -> dict:
    """Evaluate on MATH benchmark."""
    from datasets import load_dataset

    dataset = load_dataset("hendrycks/competition_math", split="test")
    if config.num_samples > 0:
        dataset = dataset.select(range(min(config.num_samples, len(dataset))))

    prompts = []
    references = []

    for example in dataset:
        prompt = (
            "<|im_start|>system\nYou are a math expert. Solve the problem and "
            "put your final answer in \\boxed{}.<|im_end|>\n"
            f"<|im_start|>user\n{example['problem']}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        prompts.append(prompt)
        references.append(example["solution"])

    responses = _generate_responses(model, tokenizer, prompts, config)

    predictions = [_extract_boxed_answer(r) for r in responses]
    ref_answers = [_extract_boxed_answer(r) for r in references]
    accuracy = compute_accuracy(predictions, ref_answers)

    return {"benchmark": "math", "accuracy": accuracy, "num_samples": len(predictions)}


def _evaluate_mmlu(model, tokenizer, config: EvalConfig) -> dict:
    """Evaluate on MMLU benchmark (subset)."""
    from datasets import load_dataset

    dataset = load_dataset("cais/mmlu", "all", split="test")
    if config.num_samples > 0:
        dataset = dataset.select(range(min(config.num_samples, len(dataset))))

    correct = 0
    total = 0

    for example in dataset:
        choices = example["choices"]
        prompt = (
            "<|im_start|>system\nAnswer the following multiple choice question.<|im_end|>\n"
            f"<|im_start|>user\n{example['question']}\n"
            f"A) {choices[0]}\nB) {choices[1]}\nC) {choices[2]}\nD) {choices[3]}\n"
            "Answer with just the letter.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=5, do_sample=False)
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        pred_letter = response.strip()[0].upper() if response.strip() else ""
        answer_map = {0: "A", 1: "B", 2: "C", 3: "D"}
        correct_letter = answer_map.get(example["answer"], "")

        if pred_letter == correct_letter:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0.0
    return {"benchmark": "mmlu", "accuracy": accuracy, "num_samples": total}


def _extract_gsm8k_answer(text: str) -> str:
    """Extract numeric answer from GSM8K response."""
    if "####" in text:
        return text.split("####")[-1].strip()
    # Try to find the last number in the response
    import re
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if numbers:
        return numbers[-1].replace(",", "")
    return ""


def _extract_boxed_answer(text: str) -> str:
    """Extract answer from \\boxed{} format."""
    import re
    match = re.search(r"\\boxed\{([^}]+)\}", text)
    if match:
        return match.group(1).strip()
    return text.strip().split("\n")[-1] if text else ""
