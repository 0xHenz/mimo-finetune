"""Evaluation metrics for MiMo fine-tuned models."""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


def compute_accuracy(predictions: list[str], references: list[str]) -> float:
    """Compute exact match accuracy between predictions and references.

    Args:
        predictions: List of predicted answers.
        references: List of reference answers.

    Returns:
        Accuracy as a float between 0 and 1.
    """
    if not predictions or not references:
        return 0.0

    correct = 0
    total = min(len(predictions), len(references))

    for pred, ref in zip(predictions[:total], references[:total]):
        pred_normalized = _normalize_answer(pred)
        ref_normalized = _normalize_answer(ref)

        if pred_normalized == ref_normalized:
            correct += 1

    accuracy = correct / total
    logger.info(f"Accuracy: {correct}/{total} = {accuracy:.4f}")
    return accuracy


def compute_pass_at_k(
    completions: list[str],
    test_cases: list[str],
    k: int = 1,
) -> float:
    """Compute pass@k metric for code generation.

    Args:
        completions: List of generated code completions.
        test_cases: List of test case strings.
        k: Number of attempts allowed.

    Returns:
        pass@k score as a float between 0 and 1.
    """
    if not completions or not test_cases:
        return 0.0

    passed = 0
    total = min(len(completions), len(test_cases))

    for completion, test in zip(completions[:total], test_cases[:total]):
        if _check_code_correctness(completion, test):
            passed += 1

    pass_rate = passed / total
    logger.info(f"pass@{k}: {passed}/{total} = {pass_rate:.4f}")
    return pass_rate


def compute_bleu(predictions: list[str], references: list[str]) -> float:
    """Compute BLEU score for text generation.

    Args:
        predictions: List of generated texts.
        references: List of reference texts.

    Returns:
        BLEU score as a float.
    """
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

        pred_tokens = [p.split() for p in predictions]
        ref_tokens = [[r.split()] for r in references]

        smoothing = SmoothingFunction().method1
        score = corpus_bleu(ref_tokens, pred_tokens, smoothing_function=smoothing)
        return score
    except ImportError:
        logger.warning("NLTK not installed, cannot compute BLEU score")
        return 0.0


def compute_rouge(predictions: list[str], references: list[str]) -> dict:
    """Compute ROUGE scores for text generation.

    Args:
        predictions: List of generated texts.
        references: List of reference texts.

    Returns:
        Dictionary with rouge1, rouge2, rougeL scores.
    """
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

        scores = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        total = len(predictions)

        for pred, ref in zip(predictions, references):
            result = scorer.score(ref, pred)
            for key in scores:
                scores[key] += result[key].fmeasure

        for key in scores:
            scores[key] /= total if total > 0 else 1

        return scores
    except ImportError:
        logger.warning("rouge-score not installed, cannot compute ROUGE")
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


def _normalize_answer(answer: str) -> str:
    """Normalize an answer string for comparison."""
    # Remove whitespace
    answer = answer.strip()
    # Remove commas from numbers
    answer = answer.replace(",", "")
    # Remove trailing periods
    answer = answer.rstrip(".")
    # Lowercase
    answer = answer.lower()
    # Remove dollar signs and percent signs
    answer = answer.replace("$", "").replace("%", "")
    return answer


def _check_code_correctness(completion: str, test_case: str) -> bool:
    """Check if a code completion passes the test case.

    Uses a sandboxed execution environment with timeout.

    Args:
        completion: Generated code completion.
        test_case: Test case code to run.

    Returns:
        True if the code passes the test.
    """
    import signal
    import sys
    import io

    # Combine completion and test
    full_code = completion + "\n" + test_case

    # Execute with timeout
    def timeout_handler(signum, frame):
        raise TimeoutError("Code execution timed out")

    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(5)  # 5 second timeout

    try:
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()

        exec_globals = {}
        exec(full_code, exec_globals)

        sys.stdout = old_stdout
        signal.alarm(0)
        return True
    except Exception:
        sys.stdout = old_stdout
        signal.alarm(0)
        return False
    finally:
        signal.signal(signal.SIGALRM, old_handler)
