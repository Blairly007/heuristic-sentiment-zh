#!/usr/bin/env python3
"""Reliability analysis of the legacy confidence mapping and dev-fitted calibrations.

Legacy mapping (v1.0.0): P(positive) = sigmoid(score / 4).
Calibrators are fitted on ChnSentiCorp dev only (experiments/calibration_params.json):
temperature scaling and Platt scaling, both minimizing negative log-likelihood.

Test is read here, and the access is appended to experiments/test_access_log.jsonl.
Writes experiments/calibration_report.json and experiments/reliability_dev.png.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from eval_harness import append_log, git_info, load_jsonl, sha256_file  # noqa: E402

from heuristic_sentiment_zh.calibration import (  # noqa: E402
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    platt_prob_positive,
    reliability_bins,
    sigmoid,
    temperature_prob_positive,
)
from heuristic_sentiment_zh.classifier import SentimentClassifier  # noqa: E402


def summarize(probs: list[float], labels: list[int]) -> dict[str, object]:
    return {
        "ece_15bin": round(expected_calibration_error(probs, labels), 4),
        "nll": round(negative_log_likelihood(probs, labels), 4),
        "brier": round(brier_score(probs, labels), 4),
        "bins": reliability_bins(probs, labels),
    }


def main() -> int:
    params = json.loads((ROOT / "experiments" / "calibration_params.json").read_text())["params"]
    report: dict[str, object] = {"bins": 15, "splits": {}}
    data = {}
    for split in ("dev", "test"):
        xs, ys = load_jsonl(ROOT / "data" / f"{split}.jsonl")
        split_rep: dict[str, object] = {}
        for mode in ("full", "rules_only"):
            clf = SentimentClassifier(mode=mode)
            scores = [clf.predict_binary(x).score for x in xs]
            p = params[mode]
            variants = {
                "legacy_sigmoid_score_over_4": [sigmoid(s / 4) for s in scores],
                "temperature_dev": [
                    temperature_prob_positive(s, p["temperature"]) for s in scores
                ],
                "platt_dev": [platt_prob_positive(s, p["platt_a"], p["platt_b"]) for s in scores],
            }
            split_rep[mode] = {k: summarize(v, ys) for k, v in variants.items()}
            data[(split, mode)] = (variants, ys)
        report["splits"][split] = split_rep  # type: ignore[index]

    commit, dirty = git_info()
    test_path = ROOT / "data" / "test.jsonl"
    append_log(
        {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": commit,
            "git_dirty": dirty,
            "dataset": "chnsenticorp-test",
            "held_out": True,
            "dataset_sha256": sha256_file(test_path),
            "config": "calibration_analysis",
            "note": "reliability of legacy confidence and dev-fitted calibrators",
            "result": {
                mode: {
                    k: {m: v[m] for m in ("ece_15bin", "nll", "brier")}
                    for k, v in report["splits"]["test"][mode].items()  # type: ignore[index]
                }
                for mode in ("full", "rules_only")
            },
        }
    )
    (ROOT / "experiments" / "calibration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for col, mode in enumerate(("full", "rules_only")):
        for row, split in enumerate(("dev", "test")):
            ax = axes[row][col]
            variants, _ = data[(split, mode)]
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
            for name, probs in variants.items():
                bins = [b for b in reliability_bins(probs, data[(split, mode)][1]) if b["count"]]
                ece = expected_calibration_error(probs, data[(split, mode)][1])
                ax.plot(
                    [b["mean_prob"] for b in bins],
                    [b["frac_positive"] for b in bins],
                    marker="o",
                    ms=3,
                    label=f"{name} ECE={ece:.4f}",
                )
            ax.set_title(f"{mode} / {split}")
            ax.set_xlabel("mean predicted P(positive)")
            ax.set_ylabel("fraction positive")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "experiments" / "reliability.png", dpi=120)

    for split in ("dev", "test"):
        for mode in ("full", "rules_only"):
            for k, v in report["splits"][split][mode].items():  # type: ignore[index]
                print(split, mode, k, "ECE", v["ece_15bin"], "NLL", v["nll"], "Brier", v["brier"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
