#!/usr/bin/env python3
"""Download cross-domain evaluation sets, verify SHA-256, and export JSONL.

Neither dataset is committed to this repository because redistribution terms are
not clearly granted for the underlying user-generated reviews.

1. waimai_10k (Chinese food-delivery reviews)
   Source: https://huggingface.co/datasets/XiangPan/waimai_10k (mirror of the
   waimai_10k set collected in SophonPlus/ChineseNlpCorpus). No license is stated
   on the dataset card. Labels are used as provided: the file stores 4000 rows
   with label 1 and 7987 rows with label 0; label 1 corresponds to positive
   reviews in the sampled rows we inspected.

2. Douban movie short comments (DMSC)
   Source: https://huggingface.co/datasets/BerlinWang/DMSC (dataset card: apache-2.0).
   Label mapping (fixed before any evaluation, never tuned):
     Star 1-2 -> 0 (negative), Star 4-5 -> 1 (positive), Star 3 -> dropped.
   Rows with an empty comment are dropped. Duplicate comment texts are kept.
   Comment text is stripped of surrounding whitespace.

Outputs:
  data/cross/waimai_10k.jsonl
  data/cross/dmsc_binary.jsonl
  data/cross/manifest.json   (row counts and SHA-256 of the exported JSONL files)
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

WAIMAI_URL = "https://huggingface.co/datasets/XiangPan/waimai_10k/resolve/main/waimai_10k.csv"
WAIMAI_SHA256 = "b8b5c11c00b51578d35937fca56e03a126b45381f1ea4b22893237cb377a26fe"
DMSC_URL = "https://huggingface.co/datasets/BerlinWang/DMSC/resolve/main/DMSC.csv.zip"
DMSC_SHA256 = "0c0950206d7653b8fca97bcb3712966b2d8f44c262bd3153811d0c491d70d4ec"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_verify(url: str, dest: Path, expected: str) -> None:
    if dest.exists() and sha256_file(dest) == expected:
        print(f"[ok] {dest.name} already verified")
        return
    print(f"[download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "heuristic-sentiment-zh/1.1"})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    actual = sha256_file(dest)
    if actual != expected:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected}, got {actual}")
    print(f"[verified] {dest.name}")


def export_waimai(src: Path, dest: Path) -> dict[str, int]:
    n = pos = 0
    with src.open(encoding="utf-8", newline="") as f, dest.open("w", encoding="utf-8") as out:
        for row in csv.DictReader(f):
            label = int(row["label"])
            text = row["review"].strip()
            if not text:
                continue
            out.write(json.dumps({"text": text, "label": label}, ensure_ascii=False) + "\n")
            n += 1
            pos += label
    return {"rows": n, "positive": pos, "negative": n - pos}


def export_dmsc(zip_path: Path, dest: Path) -> dict[str, int]:
    csv.field_size_limit(sys.maxsize)
    n = pos = dropped_neutral = dropped_empty = 0
    with zipfile.ZipFile(zip_path) as zf, zf.open("DMSC.csv") as raw:
        import io

        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        with dest.open("w", encoding="utf-8") as out:
            for row in reader:
                star = int(row["Star"])
                if star == 3:
                    dropped_neutral += 1
                    continue
                text = (row["Comment"] or "").strip()
                if not text:
                    dropped_empty += 1
                    continue
                label = 1 if star >= 4 else 0
                out.write(json.dumps({"text": text, "label": label}, ensure_ascii=False) + "\n")
                n += 1
                pos += label
    return {
        "rows": n,
        "positive": pos,
        "negative": n - pos,
        "dropped_star3": dropped_neutral,
        "dropped_empty": dropped_empty,
    }


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    cross = root / "data" / "cross"
    raw = cross / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    waimai_csv = raw / "waimai_10k.csv"
    dmsc_zip = raw / "DMSC.csv.zip"
    download_and_verify(WAIMAI_URL, waimai_csv, WAIMAI_SHA256)
    download_and_verify(DMSC_URL, dmsc_zip, DMSC_SHA256)

    manifest: dict[str, object] = {}
    w_out = cross / "waimai_10k.jsonl"
    manifest["waimai"] = export_waimai(waimai_csv, w_out)
    d_out = cross / "dmsc_binary.jsonl"
    manifest["douban-dmsc"] = export_dmsc(dmsc_zip, d_out)
    for name, path in (("waimai", w_out), ("douban-dmsc", d_out)):
        manifest[name]["jsonl_sha256"] = sha256_file(path)  # type: ignore[index]
        print(f"[exported] {path.relative_to(root)}: {manifest[name]}")
    (cross / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
