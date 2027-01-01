"""Tests for configurable bias and analytic target-prior correction (issue #2)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from heuristic_sentiment_zh import classify
from heuristic_sentiment_zh.classifier import (
    DECISION_BIAS,
    SOURCE_POSITIVE_RATE,
    SentimentClassifier,
    prior_correction,
)

ROOT = Path(__file__).resolve().parent.parent
TEXT = "这家酒店很干净，前台服务也热情"


def test_defaults_preserve_original_bias() -> None:
    full = SentimentClassifier()
    assert full.bias == DECISION_BIAS == -1.50
    assert full.prior_shift == 0.0
    assert full.effective_bias == -1.50
    rules = SentimentClassifier(mode="rules_only")
    assert rules.bias == 0.0 and rules.effective_bias == 0.0
    assert SOURCE_POSITIVE_RATE == 4799 / 9600


def test_bias_shifts_score_exactly() -> None:
    base = SentimentClassifier().predict_binary(TEXT).score
    shifted = SentimentClassifier(bias=0.0).predict_binary(TEXT).score
    assert math.isclose(shifted - base, 1.50, abs_tol=1e-9)
    custom = SentimentClassifier(bias=2.25).predict_binary(TEXT).score
    assert math.isclose(custom - base, 3.75, abs_tol=1e-9)


def test_bias_can_flip_label() -> None:
    # Find a text whose default score is slightly negative, then push it positive.
    clf = SentimentClassifier()
    for text in ("一般般吧，说不上好也说不上差。", "房间", "还行", "味道一般"):
        s = clf.predict_binary(text).score
        if -3.0 < s < 0.0:
            assert SentimentClassifier(bias=-1.5 - s + 0.01).predict_binary(text).label == 1
            return
    pytest.skip("no near-boundary sample among candidates")


def test_prior_correction_formula() -> None:
    p = 0.7755
    expected = math.log(p / (1 - p)) - math.log(SOURCE_POSITIVE_RATE / (1 - SOURCE_POSITIVE_RATE))
    assert math.isclose(prior_correction(p), expected, abs_tol=1e-12)
    assert math.isclose(prior_correction(SOURCE_POSITIVE_RATE), 0.0, abs_tol=1e-12)
    assert prior_correction(0.3337) < 0 < prior_correction(0.7755)


def test_target_prior_adds_to_bias() -> None:
    base = SentimentClassifier().predict_binary(TEXT).score
    corrected = SentimentClassifier(target_prior=0.7755).predict_binary(TEXT).score
    assert math.isclose(corrected - base, prior_correction(0.7755), abs_tol=1e-9)
    both = SentimentClassifier(bias=0.0, target_prior=0.7755)
    assert math.isclose(both.effective_bias, prior_correction(0.7755), abs_tol=1e-12)
    both_score = both.predict_binary(TEXT).score
    assert math.isclose(both_score - base, 1.50 + prior_correction(0.7755), abs_tol=1e-9)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")])
def test_invalid_target_prior_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        SentimentClassifier(target_prior=bad)
    with pytest.raises(ValueError):
        prior_correction(bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_invalid_bias_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        SentimentClassifier(bias=bad)


def test_abstain_uses_shifted_score() -> None:
    # With a huge positive bias a no-evidence text still abstains (no hits),
    # while a low-margin text can stop abstaining once shifted away from 0.
    assert SentimentClassifier(bias=50.0).predict("").abstained
    clf = SentimentClassifier()
    for text in ("一般般吧，说不上好也说不上差。", "还行", "味道一般", "房间还行"):
        p = clf.predict(text)
        if p.abstained and p.abstain_reason == "low_margin":
            moved = SentimentClassifier(bias=-1.5 + 5.0).predict(text)
            assert not moved.abstained
            return
    pytest.skip("no low-margin sample among candidates")


def test_classify_kwargs_do_not_change_default_cache() -> None:
    before = classify(TEXT).score
    classify(TEXT, bias=3.0)
    classify(TEXT, target_prior=0.9)
    assert classify(TEXT).score == before


def test_cli_bias_and_prior_flags() -> None:
    def run(*args: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "heuristic_sentiment_zh", "--json", "--force-binary", *args, TEXT],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        return {"code": proc.returncode, "out": proc.stdout, "err": proc.stderr}

    base = json.loads(run()["out"])["score"]
    zero = json.loads(run("--bias", "0")["out"])["score"]
    assert math.isclose(zero - base, 1.5, abs_tol=1e-3)
    prior = json.loads(run("--target-prior", "0.7755")["out"])["score"]
    assert math.isclose(prior - base, prior_correction(0.7755), abs_tol=1e-3)
    for bad in ("0", "1", "1.7"):
        assert run("--target-prior", bad)["code"] != 0


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_python_js_parity_with_bias_and_prior() -> None:
    texts = [TEXT, "隔音太差，不会再住了", "", "一般般吧，说不上好也说不上差。", "虽然价格有点贵，不过质量确实过硬"]
    settings = [
        {},
        {"bias": 0.0},
        {"bias": 0.5},
        {"targetPrior": 0.7755},
        {"targetPrior": 0.3337},
        {"bias": 0.0, "targetPrior": 0.7755},
    ]
    script = (
        "const fs=require('fs');"
        "const {HL_RAW_RULES}=require('./docs/rules_data.js');"
        "const {classifyText}=require('./docs/classifier.js');"
        "const inp=JSON.parse(fs.readFileSync(0,'utf8'));"
        "const out=[];"
        "for (const s of inp.settings) for (const t of inp.texts) {"
        "  const r=classifyText(t, HL_RAW_RULES, true, s);"
        "  out.push({label:r.label, score:r.score, abstained:r.abstained});"
        "}"
        "process.stdout.write(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "-e", script],
        input=json.dumps({"texts": texts, "settings": settings}),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    js = json.loads(proc.stdout)
    i = 0
    for s in settings:
        clf = SentimentClassifier(bias=s.get("bias"), target_prior=s.get("targetPrior"))
        for t in texts:
            p = clf.predict(t)
            assert p.label == js[i]["label"], (s, t)
            assert abs(p.score - js[i]["score"]) < 1e-9, (s, t)
            assert p.abstained == js[i]["abstained"], (s, t)
            i += 1
