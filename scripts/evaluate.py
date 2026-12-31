#!/usr/bin/env python3
"""Evaluate forced binary predictions on the dev split and measure inference speed.

Held-out sets (test, cross-domain) can only be evaluated through scripts/eval_harness.py,
which logs every access.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from heuristic_sentiment_zh.classifier import SentimentClassifier


def evaluate_split(split_path: Path) -> dict[str, object]:
    rows = [json.loads(line) for line in split_path.open(encoding="utf-8")]
    clf = SentimentClassifier()
    # Warm-up
    clf.predict_binary(rows[0]["text"])

    tp = tn = fp = fn = 0
    t0 = time.perf_counter()
    for row in rows:
        pred = clf.predict_binary(row["text"])
        y = int(row["label"])
        if pred.label == 1 and y == 1:
            tp += 1
        elif pred.label == 0 and y == 0:
            tn += 1
        elif pred.label == 1 and y == 0:
            fp += 1
        else:
            fn += 1
    elapsed = time.perf_counter() - t0

    n = len(rows)
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    return {
        "n": n,
        "correct": tp + tn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "elapsed_sec": round(elapsed, 4),
        "ms_per_review": round(elapsed * 1000 / n, 3),
        "reviews_per_sec": round(n / elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["dev"],
        default="dev",
        help="only dev is allowed here; held-out sets must go through scripts/eval_harness.py",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    split_path = root / "data" / f"{args.split}.jsonl"
    metrics = evaluate_split(split_path)
    print(f"=== Heuristic Learning Classifier [{args.split}] ===")
    print(f"Accuracy : {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['n']})")
    print(f"Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}")
    print(f"Confusion: TP={metrics['tp']} TN={metrics['tn']} FP={metrics['fp']} FN={metrics['fn']}")
    print(f"Speed    : {metrics['reviews_per_sec']} reviews/sec ({metrics['ms_per_review']} ms/review)")

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
