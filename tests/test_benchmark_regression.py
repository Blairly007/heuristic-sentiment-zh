"""Regression tests ensuring benchmark metrics match README & experiments/final_test_metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from heuristic_sentiment_zh import SentimentClassifier

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_DEV_CORRECT = 1065
EXPECTED_DEV_TOTAL = 1200
EXPECTED_TEST_CORRECT = 1060
EXPECTED_TEST_TOTAL = 1200


def test_recorded_metrics_match_readme() -> None:
    metrics_path = ROOT / "experiments" / "final_test_metrics.json"
    readme_path = ROOT / "README.md"
    assert metrics_path.exists(), "experiments/final_test_metrics.json must exist"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["correct"] == EXPECTED_TEST_CORRECT
    assert metrics["n"] == EXPECTED_TEST_TOTAL
    assert metrics["accuracy"] == 0.8833

    readme = readme_path.read_text(encoding="utf-8")
    assert "88.75%" in readme, "README must report exact dev accuracy 88.75%"
    assert "88.33%" in readme, "README must report exact test accuracy 88.33%"


@pytest.mark.skipif(
    not (ROOT / "data" / "dev.jsonl").exists() or not (ROOT / "data" / "test.jsonl").exists(),
    reason="ChnSentiCorp dataset not downloaded locally (run scripts/download_data.py)",
)
def test_live_dataset_benchmark_regression() -> None:
    clf = SentimentClassifier()

    dev_rows = [json.loads(line) for line in (ROOT / "data" / "dev.jsonl").open(encoding="utf-8")]
    dev_correct = sum(1 for r in dev_rows if clf.predict(r["text"]).label == int(r["label"]))
    assert len(dev_rows) == EXPECTED_DEV_TOTAL
    assert dev_correct == EXPECTED_DEV_CORRECT

    test_rows = [json.loads(line) for line in (ROOT / "data" / "test.jsonl").open(encoding="utf-8")]
    test_correct = sum(1 for r in test_rows if clf.predict(r["text"]).label == int(r["label"]))
    assert len(test_rows) == EXPECTED_TEST_TOTAL
    assert test_correct == EXPECTED_TEST_CORRECT
