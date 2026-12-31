"""Fail if a held-out evaluation set is read outside the auditable harness.

Held-out sets: ChnSentiCorp test, waimai_10k, Douban DMSC. Only
scripts/eval_harness.py may reference their file names, so every access is logged
in experiments/test_access_log.jsonl. scripts/download_data.py and
scripts/download_cross_domain.py write these files but never evaluate them.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELD_OUT_NAMES = ("test.jsonl", "waimai_10k.jsonl", "dmsc_binary.jsonl")
ALLOWED = {
    Path("scripts/eval_harness.py"),
    Path("scripts/download_data.py"),
    Path("scripts/download_cross_domain.py"),
    Path("tests/test_eval_audit.py"),
    Path("scripts/duplicate_audit.py"),  # logs its own test access
    Path("scripts/calibration_report.py"),  # logs its own test access
}


def test_held_out_sets_only_read_by_harness() -> None:
    offenders: list[str] = []
    for folder in ("src", "scripts", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            rel = path.relative_to(ROOT)
            if rel in ALLOWED:
                continue
            text = path.read_text(encoding="utf-8")
            for name in HELD_OUT_NAMES:
                if name in text:
                    offenders.append(f"{rel} references {name}")
    assert not offenders, "held-out sets must be evaluated via scripts/eval_harness.py: " + "; ".join(
        offenders
    )


def test_legacy_eval_scripts_reject_test_split() -> None:
    import subprocess
    import sys

    for script in ("scripts/evaluate.py", "scripts/baselines.py"):
        proc = subprocess.run(
            [sys.executable, script, "--split", "test"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, f"{script} must refuse --split test"


def test_access_log_is_well_formed() -> None:
    log = ROOT / "experiments" / "test_access_log.jsonl"
    assert log.exists(), "experiments/test_access_log.jsonl must be committed"
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        for key in ("timestamp_utc", "git_commit", "dataset", "config", "result"):
            assert key in entry, f"log entry missing {key}: {entry}"
