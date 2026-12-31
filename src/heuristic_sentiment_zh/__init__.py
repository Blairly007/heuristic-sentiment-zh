"""Heuristic Learning Chinese review sentiment classifier."""

from heuristic_sentiment_zh.classifier import (
    Prediction,
    RuleHit,
    SentimentClassifier,
    classify,
    preprocess,
)

__version__ = "1.0.0"

__all__ = [
    "Prediction",
    "RuleHit",
    "SentimentClassifier",
    "__version__",
    "classify",
    "preprocess",
]
