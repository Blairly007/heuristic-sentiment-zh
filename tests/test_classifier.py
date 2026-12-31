"""Unit tests for the Heuristic Learning Chinese sentiment classifier."""

from __future__ import annotations

import json
import subprocess
import sys

from heuristic_sentiment_zh import Prediction, classify, preprocess


def test_clear_positive_and_negative() -> None:
    pos = classify("这家酒店很干净，前台服务也热情，交通便利，下次还会来住！")
    neg = classify("房间太小而且隔音差，服务态度极其恶劣，非常失望，再也不来了。")
    assert isinstance(pos, Prediction)
    assert pos.label == 1 and pos.sentiment == "正面" and pos.score > 0
    assert neg.label == 0 and neg.sentiment == "负面" and neg.score < 0
    assert len(pos.hits) > 0 and len(neg.hits) > 0


def test_negation_flip() -> None:
    pos = classify("服务态度很好，非常满意")
    neg = classify("服务态度不好，非常不满意")
    assert pos.label == 1
    assert neg.label == 0
    assert neg.score < pos.score


def test_contrast_and_concessive_weighting() -> None:
    pred = classify("虽然房间有点小，但是非常干净整洁，性价比超高，总体来说很满意。")
    assert pred.label == 1
    tags = {t for h in pred.hits for t in h.tags}
    assert "让步降权" in tags
    assert "转折加权" in tags or "总结加权" in tags


def test_traditional_chinese_normalization() -> None:
    pred = classify("這間酒店環境乾淨，服務態度熱情，值得推薦！")
    assert pred.label == 1
    assert "这" in preprocess("這間酒店")
    assert "服务" in preprocess("服務態度")


def test_merchant_reply_stripping() -> None:
    text = "价格实惠，房间干净。宾馆反馈 2008年4月17日 ：希望下次再入住本酒店。"
    cleaned = preprocess(text)
    assert "宾馆反馈" not in cleaned
    assert classify(text).label == 1


def test_punctuation_rules() -> None:
    pred = classify("这是什么鬼服务？！等了半天没人理？？？")
    assert pred.label == 0
    assert any("标点规则" in h.tags for h in pred.hits)


def test_empty_and_non_chinese_inputs() -> None:
    pred = classify("")
    assert pred.label in (0, 1)
    assert pred.clauses_count == 0
    pred_ascii = classify("   !!!   ")
    assert pred_ascii.label in (0, 1)


def test_cli_json_output() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "heuristic_sentiment_zh", "--json", "这家酒店很干净，非常满意"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["label"] == 1
    assert payload["sentiment"] == "正面"
    assert isinstance(payload["hits"], list) and len(payload["hits"]) > 0
