#!/usr/bin/env python3
"""Reference baselines (majority class, MultinomialNB, LogisticRegression) on ChnSentiCorp.

Clearly labeled as reference baselines for comparison only — NOT part of the HL classifier.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB


def load_jsonl(path: Path) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["dev"],
        default="dev",
        help="only dev is allowed here; held-out sets must go through scripts/eval_harness.py",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    train_x, train_y = load_jsonl(root / "data" / "train.jsonl")
    eval_x, eval_y = load_jsonl(root / "data" / f"{args.split}.jsonl")

    # 1. Majority class
    maj = Counter(train_y).most_common(1)[0][0]
    maj_acc = sum(1 for y in eval_y if y == maj) / len(eval_y)
    print(f"Majority class (pred={maj}) [{args.split}]: {maj_acc:.4f} ({sum(1 for y in eval_y if y == maj)}/{len(eval_y)})")

    # 2. MultinomialNB (char 1-3 grams)
    t0 = time.perf_counter()
    vec_nb = CountVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2)
    X_tr = vec_nb.fit_transform(train_x)
    X_ev = vec_nb.transform(eval_x)
    nb = MultinomialNB(alpha=1.0).fit(X_tr, train_y)
    pred_nb = nb.predict(X_ev)
    dt_nb = time.perf_counter() - t0
    nb_acc = sum(int(p == y) for p, y in zip(pred_nb, eval_y, strict=True)) / len(eval_y)
    print(f"MultinomialNB char(1-3) [{args.split}]: {nb_acc:.4f} ({sum(int(p == y) for p, y in zip(pred_nb, eval_y, strict=True))}/{len(eval_y)}) [{dt_nb:.2f}s]")

    # 3. LogisticRegression TF-IDF (char 1-3 grams)
    t0 = time.perf_counter()
    vec_lr = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
    X_tr = vec_lr.fit_transform(train_x)
    X_ev = vec_lr.transform(eval_x)
    lr = LogisticRegression(max_iter=1000, C=2.0).fit(X_tr, train_y)
    pred_lr = lr.predict(X_ev)
    dt_lr = time.perf_counter() - t0
    lr_acc = sum(int(p == y) for p, y in zip(pred_lr, eval_y, strict=True)) / len(eval_y)
    print(f"LogisticRegression TF-IDF char(1-3) [{args.split}]: {lr_acc:.4f} ({sum(int(p == y) for p, y in zip(pred_lr, eval_y, strict=True))}/{len(eval_y)}) [{dt_lr:.2f}s]")


if __name__ == "__main__":
    main()
