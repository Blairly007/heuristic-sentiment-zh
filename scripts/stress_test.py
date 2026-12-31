#!/usr/bin/env python3
"""Run the documented stress cases (experiments/stress_cases.json) and print actual outputs.

These cases are diagnostic only. They are not used to tune the classifier.
"""

from __future__ import annotations

import json
from pathlib import Path

from heuristic_sentiment_zh.classifier import SentimentClassifier

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    cases = json.loads((ROOT / "experiments" / "stress_cases.json").read_text(encoding="utf-8"))["cases"]
    results = []
    for case in cases:
        row = {"text": case["text"], "expected": case["expected"], "note": case["note"]}
        for mode in ("full", "rules_only"):
            clf = SentimentClassifier(mode=mode)
            pred = clf.predict(case["text"])
            binary = clf.predict_binary(case["text"])
            top = sorted(pred.hits, key=lambda h: abs(h.contribution), reverse=True)[:5]
            row[mode] = {
                "output": pred.sentiment,
                "score": round(pred.score, 2),
                "binary_without_abstain": binary.sentiment,
                "abstain_reason": pred.abstain_reason,
                "top_hits": [[h.term, round(h.contribution, 2)] for h in top],
            }
        results.append(row)
    out = ROOT / "experiments" / "stress_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in results:
        print(row["text"], "| expected:", row["expected"])
        for mode in ("full", "rules_only"):
            m = row[mode]
            print(f"   {mode}: {m['output']} score={m['score']:+.2f} binary={m['binary_without_abstain']} hits={m['top_hits']}")


if __name__ == "__main__":
    main()
