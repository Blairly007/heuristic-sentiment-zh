#!/usr/bin/env python3
"""Measure exact and near-duplicate overlap between ChnSentiCorp train and dev/test.

Normalization: Traditional->Simplified mapping used by the classifier, then keep only
letters, digits and CJK characters (drops punctuation and whitespace), lowercased.

- exact duplicate: normalized text identical to some train text.
- near duplicate: character 3-gram Jaccard similarity >= 0.8 with some train text
  (candidates from an inverted index; exact duplicates are counted separately).

Reads dev/test, so it appends an entry to experiments/test_access_log.jsonl.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from eval_harness import append_log, git_info, load_jsonl, sha256_file  # noqa: E402

from heuristic_sentiment_zh.classifier import SentimentClassifier, preprocess  # noqa: E402

KEEP_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
NEAR_THRESHOLD = 0.8


def norm(text: str) -> str:
    return KEEP_RE.sub("", preprocess(text).lower())


def shingles(text: str, k: int = 3) -> frozenset[str]:
    if len(text) < k:
        return frozenset([text]) if text else frozenset()
    return frozenset(text[i : i + k] for i in range(len(text) - k + 1))


def main() -> int:
    train_x, train_y = load_jsonl(ROOT / "data" / "train.jsonl")
    train_norm = [norm(t) for t in train_x]
    train_set: dict[str, set[int]] = defaultdict(set)
    for t, y in zip(train_norm, train_y, strict=True):
        train_set[t].add(y)
    train_sh = [shingles(t) for t in train_norm]
    index: dict[str, list[int]] = defaultdict(list)
    for i, sh in enumerate(train_sh):
        for s in sh:
            index[s].append(i)

    report: dict[str, object] = {"near_threshold": NEAR_THRESHOLD, "splits": {}}
    commit, dirty = git_info()
    for split in ("dev", "test"):
        path = ROOT / "data" / f"{split}.jsonl"
        xs, ys = load_jsonl(path)
        exact: list[int] = []
        near: list[int] = []
        label_conflict = 0
        for j, (x, y) in enumerate(zip(xs, ys, strict=True)):
            nx = norm(x)
            if nx in train_set:
                exact.append(j)
                if y not in train_set[nx]:
                    label_conflict += 1
                continue
            sh = shingles(nx)
            cands: set[int] = set()
            for s in sh:
                cands.update(index.get(s, ()))
            best = 0.0
            for c in cands:
                union = len(sh | train_sh[c])
                if union:
                    best = max(best, len(sh & train_sh[c]) / union)
            if best >= NEAR_THRESHOLD:
                near.append(j)
        dup = set(exact) | set(near)
        row: dict[str, object] = {
            "n": len(xs),
            "exact_duplicates_of_train": len(exact),
            "exact_duplicates_with_conflicting_train_label": label_conflict,
            "near_duplicates_of_train": len(near),
        }
        if split == "test":
            for mode in ("full", "rules_only"):
                clf = SentimentClassifier(mode=mode)
                correct_all = 0
                correct_clean = 0
                for j, (x, y) in enumerate(zip(xs, ys, strict=True)):
                    ok = clf.predict_binary(x).label == y
                    correct_all += ok
                    if j not in dup:
                        correct_clean += ok
                clean_n = len(xs) - len(dup)
                row[mode] = {
                    "accuracy_all": round(correct_all / len(xs), 4),
                    "correct_all": correct_all,
                    "accuracy_excluding_duplicates": round(correct_clean / clean_n, 4),
                    "correct_excluding_duplicates": correct_clean,
                    "n_excluding_duplicates": clean_n,
                }
        report["splits"][split] = row  # type: ignore[index]
        if split == "test":
            append_log(
                {
                    "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "git_commit": commit,
                    "git_dirty": dirty,
                    "dataset": "chnsenticorp-test",
                    "held_out": True,
                    "dataset_sha256": sha256_file(path),
                    "config": "duplicate_audit",
                    "note": "exact/near duplicate overlap with train; accuracy excluding duplicates",
                    "result": row,
                }
            )
    out = ROOT / "experiments" / "duplicate_audit.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
