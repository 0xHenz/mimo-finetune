"""Tests for evaluation metrics."""

import pytest

from mimo_finetune.evaluation.metrics import compute_accuracy, _normalize_answer


class TestComputeAccuracy:
    def test_perfect_accuracy(self):
        predictions = ["42", "100", "7"]
        references = ["42", "100", "7"]
        assert compute_accuracy(predictions, references) == 1.0

    def test_zero_accuracy(self):
        predictions = ["1", "2", "3"]
        references = ["4", "5", "6"]
        assert compute_accuracy(predictions, references) == 0.0

    def test_partial_accuracy(self):
        predictions = ["42", "wrong", "7"]
        references = ["42", "100", "7"]
        assert abs(compute_accuracy(predictions, references) - 2 / 3) < 1e-6

    def test_empty_inputs(self):
        assert compute_accuracy([], []) == 0.0

    def test_normalized_comparison(self):
        predictions = ["42", "$100", "7.0"]
        references = ["42", "100", "7.0"]
        assert compute_accuracy(predictions, references) == 1.0


class TestNormalizeAnswer:
    def test_strip_whitespace(self):
        assert _normalize_answer("  42  ") == "42"

    def test_remove_commas(self):
        assert _normalize_answer("1,000,000") == "1000000"

    def test_remove_dollar_sign(self):
        assert _normalize_answer("$42") == "42"

    def test_lowercase(self):
        assert _normalize_answer("YES") == "yes"

    def test_remove_trailing_period(self):
        assert _normalize_answer("42.") == "42"
