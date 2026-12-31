#!/usr/bin/env python3
"""Download ChnSentiCorp from Hugging Face, verify SHA-256 checksums, and export JSONL."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/datasets/lansinuote/ChnSentiCorp/resolve/main"

SPLITS = {
    "train": {
        "remote": "data/train-00000-of-00001-02f200ca5f2a7868.parquet",
        "sha256": "127c29d868a0978ff024d5ff36c4283f180a55cb9bf62cbd9616397237488d66",
    },
    "dev": {
        "remote": "data/validation-00000-of-00001-405befbaa3bcf1a2.parquet",
        "sha256": "7730cae007e8f795ed72de0201578ce05ea3a2dd0fee6369e711d35c2da26163",
    },
    "test": {
        "remote": "data/test-00000-of-00001-5372924f059fe767.parquet",
        "sha256": "39757c28f36e9d64d08dd29b3d5e0c53cc4930cde4d0af0f4cf24a66127283f5",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_verify(url: str, dest: Path, expected_sha256: str) -> None:
    if dest.exists() and sha256_file(dest) == expected_sha256:
        print(f"[ok] {dest.name} already verified")
        return
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "heuristic-sentiment-zh/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    actual = sha256_file(dest)
    if actual != expected_sha256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
        )
    print(f"[verified] {dest.name} ({actual[:16]}...)")


def convert_parquet_to_jsonl(parquet_path: Path, jsonl_path: Path) -> int:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "pyarrow is required to convert downloaded parquet files to JSONL. "
            "Install dev dependencies: uv pip install -e '.[dev]' or pip install pyarrow"
        ) from exc

    table = pq.read_table(parquet_path)
    texts = table["text"].to_pylist()
    labels = table["label"].to_pylist()
    count = 0
    with jsonl_path.open("w", encoding="utf-8") as f:
        for text, label in zip(texts, labels, strict=True):
            row = {"text": str(text), "label": int(label)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for split, meta in SPLITS.items():
        parquet_path = raw_dir / f"{split}.parquet"
        jsonl_path = data_dir / f"{split}.jsonl"
        download_and_verify(f"{BASE_URL}/{meta['remote']}", parquet_path, meta["sha256"])
        n = convert_parquet_to_jsonl(parquet_path, jsonl_path)
        print(f"[exported] {jsonl_path.relative_to(root)}: {n} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
