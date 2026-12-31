"""Reliability (calibration) metrics for the legacy confidence output.

The v1.0.0 CLI/web demo displayed ``confidence = sigmoid(|score| / 4)``. That number
was never calibrated, so it must not be read as a probability. This module keeps the
legacy mapping only so its reliability can be measured, and provides ECE / reliability
bins. Probabilities here are P(positive); the legacy mapping is converted to
P(positive) = confidence if the prediction is positive, else 1 - confidence.
"""

from __future__ import annotations

import math

LEGACY_TEMPERATURE = 4.0


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def legacy_prob_positive(score: float) -> float:
    """v1.0.0 mapping from score to P(positive): sigmoid(score / 4)."""
    return sigmoid(score / LEGACY_TEMPERATURE)


def temperature_prob_positive(score: float, temperature: float) -> float:
    return sigmoid(score / temperature)


def platt_prob_positive(score: float, a: float, b: float) -> float:
    return sigmoid(a * score + b)


def reliability_bins(
    probs: list[float], labels: list[int], n_bins: int = 15
) -> list[dict[str, float | int]]:
    """Equal-width bins over P(positive) in [0, 1]."""
    bins: list[dict[str, float | int]] = []
    n = len(labels)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [
            i
            for i, p in enumerate(probs)
            if p >= lo and (p < hi or (b == n_bins - 1 and p <= hi))
        ]
        row: dict[str, float | int] = {"lo": round(lo, 4), "hi": round(hi, 4), "count": len(idx)}
        if idx:
            row["mean_prob"] = round(sum(probs[i] for i in idx) / len(idx), 4)
            row["frac_positive"] = round(sum(labels[i] for i in idx) / len(idx), 4)
        bins.append(row)
    assert sum(int(r["count"]) for r in bins) == n
    return bins


def expected_calibration_error(probs: list[float], labels: list[int], n_bins: int = 15) -> float:
    n = len(labels)
    total = 0.0
    for row in reliability_bins(probs, labels, n_bins):
        if row["count"]:
            total += int(row["count"]) / n * abs(float(row["frac_positive"]) - float(row["mean_prob"]))
    return total


def negative_log_likelihood(probs: list[float], labels: list[int]) -> float:
    eps = 1e-12
    return -sum(
        y * math.log(max(p, eps)) + (1 - y) * math.log(max(1 - p, eps))
        for p, y in zip(probs, labels, strict=True)
    ) / len(labels)


def brier_score(probs: list[float], labels: list[int]) -> float:
    return sum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / len(labels)
