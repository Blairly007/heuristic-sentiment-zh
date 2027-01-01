#!/usr/bin/env python3
"""Auditable evaluation harness.

This is the ONLY supported entry point for reading held-out evaluation sets:
  * chnsenticorp-test  (data/test.jsonl)
  * waimai             (data/cross/waimai_10k.jsonl)
  * douban-dmsc        (data/cross/dmsc_binary.jsonl)

Every access appends one JSON line to experiments/test_access_log.jsonl with a UTC
timestamp, the git commit, whether the working tree was dirty, the dataset, its
SHA-256, the model configuration, and the result. Commit the log after each run.

Usage:
  python scripts/eval_harness.py --dataset chnsenticorp-dev --config full
  python scripts/eval_harness.py --dataset chnsenticorp-test --config rules_only --note "..."
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "experiments" / "test_access_log.jsonl"

DATASETS = {
    "chnsenticorp-dev": ROOT / "data" / "dev.jsonl",
    "chnsenticorp-test": ROOT / "data" / "test.jsonl",
    "waimai": ROOT / "data" / "cross" / "waimai_10k.jsonl",
    "douban-dmsc": ROOT / "data" / "cross" / "dmsc_binary.jsonl",
}
HELD_OUT = {"chnsenticorp-test", "waimai", "douban-dmsc"}
CONFIGS = (
    "full",
    "rules_only",
    "nb",
    "lr",
    "majority",
    "nb14",
    "lr14",
    "nb14_prep",
    "lr14_prep",
)
CURRENT_LABELS: list[int] = []
ABSTAIN_STATS: dict[str, object] = {}


def load_jsonl(path: Path) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                texts.append(row["text"])
                labels.append(int(row["label"]))
    return texts, labels


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> tuple[str, bool]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return commit, bool(status)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", True


def train_sklearn(kind: str):
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB

    train_x, train_y = load_jsonl(ROOT / "data" / "train.jsonl")
    if kind.startswith("nb"):
        vec = CountVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2)
        model = MultinomialNB(alpha=1.0)
    else:
        vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
        model = LogisticRegression(max_iter=1000, C=2.0)
    if kind.endswith("14") or kind.endswith("prep"):
        vec.set_params(ngram_range=(1, 4))
    if kind.endswith("prep"):
        from heuristic_sentiment_zh.classifier import preprocess

        train_x = [preprocess(t) for t in train_x]
    model.fit(vec.fit_transform(train_x), train_y)
    return vec, model, kind.endswith("prep")


def predict_all(
    config: str,
    texts: list[str],
    bias: float | None = None,
    target_prior: float | None = None,
) -> tuple[list[int], list[float] | None]:
    """Return predicted labels and, when available, P(positive) from the model itself."""
    if config in ("full", "rules_only"):
        from heuristic_sentiment_zh.classifier import SentimentClassifier

        clf = SentimentClassifier(mode=config, bias=bias, target_prior=target_prior)
        preds = [clf.predict_binary(t) for t in texts]
        decided = [clf.predict(t) for t in texts]
        answered = [(d, y) for d, y in zip(decided, CURRENT_LABELS, strict=True) if not d.abstained]
        ABSTAIN_STATS.clear()
        ABSTAIN_STATS.update(
            {
                "coverage": round(len(answered) / len(texts), 4),
                "answered": len(answered),
                "abstained": len(texts) - len(answered),
                "accuracy_on_answered": round(
                    sum(d.label == y for d, y in answered) / len(answered), 4
                )
                if answered
                else None,
                "abstain_no_evidence": sum(d.abstain_reason == "no_evidence" for d in decided),
                "abstain_low_margin": sum(d.abstain_reason == "low_margin" for d in decided),
            }
        )
        return [p.label for p in preds], [p.prob_positive for p in preds]
    if config == "majority":
        _, train_y = load_jsonl(ROOT / "data" / "train.jsonl")
        maj = Counter(train_y).most_common(1)[0][0]
        return [maj] * len(texts), None
    vec, model, prep = train_sklearn(config)
    if prep:
        from heuristic_sentiment_zh.classifier import preprocess

        texts = [preprocess(t) for t in texts]
    x = vec.transform(texts)
    preds = [int(p) for p in model.predict(x)]
    probs = [float(p) for p in model.predict_proba(x)[:, 1]]
    return preds, probs


def metrics(labels: list[int], preds: list[int]) -> dict[str, object]:
    tp = sum(1 for y, p in zip(labels, preds, strict=True) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds, strict=True) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds, strict=True) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds, strict=True) if y == 1 and p == 0)
    n = len(labels)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    prec_neg = tn / (tn + fn) if tn + fn else 0.0
    rec_neg = tn / (tn + fp) if tn + fp else 0.0
    f1_neg = 2 * prec_neg * rec_neg / (prec_neg + rec_neg) if prec_neg + rec_neg else 0.0
    return {
        "n": n,
        "correct": tp + tn,
        "accuracy": round((tp + tn) / n, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "macro_f1": round((f1 + f1_neg) / 2, 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "positive_rate_gold": round(sum(labels) / n, 4),
    }


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def score_diagnostics(scored: list[tuple[float, int]]) -> dict[str, object]:
    """Score distribution by gold label, predicted-positive rate, and oracle threshold sweep."""
    out: dict[str, object] = {}
    for name, subset in (
        ("all", [s for s, _ in scored]),
        ("gold_positive", [s for s, y in scored if y == 1]),
        ("gold_negative", [s for s, y in scored if y == 0]),
    ):
        vals = sorted(subset)
        out[name] = {
            "n": len(vals),
            "mean": round(sum(vals) / len(vals), 3) if vals else None,
            "p10": round(_quantile(vals, 0.10), 3),
            "p25": round(_quantile(vals, 0.25), 3),
            "p50": round(_quantile(vals, 0.50), 3),
            "p75": round(_quantile(vals, 0.75), 3),
            "p90": round(_quantile(vals, 0.90), 3),
        }
    n = len(scored)
    out["predicted_positive_rate"] = round(sum(1 for s, _ in scored if s >= 0) / n, 4)
    sweep = []
    t = -20.0
    while t <= 20.0 + 1e-9:
        preds = [1 if s >= t else 0 for s, _ in scored]
        m = metrics([y for _, y in scored], preds)
        sweep.append(
            {
                "threshold": round(t, 2),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "fn": m["fn"],
                "fp": m["fp"],
                "predicted_positive_rate": round(sum(preds) / n, 4),
            }
        )
        t += 1.0
    out["oracle_threshold_sweep"] = sweep
    best = max(sweep, key=lambda r: r["macro_f1"])
    out["oracle_best_by_macro_f1"] = best
    return out


def append_log(entry: dict[str, object]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--config", required=True, choices=CONFIGS)
    parser.add_argument("--note", default="", help="free-text note recorded in the log")
    parser.add_argument("--bias", type=float, default=None, help="override initial bias (full/rules_only)")
    parser.add_argument(
        "--target-prior",
        type=float,
        default=None,
        help="apply analytic prior correction for this target positive rate (full/rules_only)",
    )
    parser.add_argument(
        "--score-diagnostics",
        action="store_true",
        help="also record score distribution and an oracle threshold sweep (uses labels; diagnostic only)",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    path = DATASETS[args.dataset]
    if not path.exists():
        raise SystemExit(f"{path.relative_to(ROOT)} not found; run the download scripts first.")

    commit, dirty = git_info()
    texts, labels = load_jsonl(path)
    CURRENT_LABELS.clear()
    CURRENT_LABELS.extend(labels)
    ABSTAIN_STATS.clear()
    t0 = time.perf_counter()
    if (args.bias is not None or args.target_prior is not None or args.score_diagnostics) and (
        args.config not in ("full", "rules_only")
    ):
        parser.error("--bias/--target-prior/--score-diagnostics only apply to full or rules_only")
    preds, probs = predict_all(args.config, texts, bias=args.bias, target_prior=args.target_prior)
    elapsed = time.perf_counter() - t0
    result = metrics(labels, preds)
    result["elapsed_sec"] = round(elapsed, 3)

    if ABSTAIN_STATS:
        result["abstain"] = dict(ABSTAIN_STATS)
    if probs is not None and args.config in ("full", "rules_only"):
        from heuristic_sentiment_zh.calibration import expected_calibration_error

        result["ece_15bin"] = round(expected_calibration_error(probs, labels), 4)

    if args.score_diagnostics:
        from heuristic_sentiment_zh.classifier import SentimentClassifier

        clf = SentimentClassifier(mode=args.config, bias=args.bias, target_prior=args.target_prior)
        scored = [(clf.predict_binary(t).score, y) for t, y in zip(texts, labels, strict=True)]
        result["score_diagnostics"] = score_diagnostics(scored)
        result["effective_bias"] = round(clf.effective_bias, 4)

    entry = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "dataset": args.dataset,
        "held_out": args.dataset in HELD_OUT,
        "dataset_sha256": sha256_file(path),
        "config": args.config,
        "bias": args.bias,
        "target_prior": args.target_prior,
        "note": args.note,
        "result": result,
    }
    append_log(entry)
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
