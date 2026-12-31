"""Verify 100% prediction & score parity between Python classifier and docs/classifier.js."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from heuristic_sentiment_zh import classify

ROOT = Path(__file__).resolve().parent.parent

PARITY_CASES = [
    "这家酒店很干净，前台服务也热情，下次还会来住！",
    "本来以为不错，结果隔音太差了，半夜吵得睡不着，不会再住了。",
    "雖然房間不算大，但位置方便，服務態度很好，值得推薦。",
    "书的内容很空洞，错别字还多，完全不推荐，浪费钱。",
    "电脑做工很扎实，散热也不错，性价比挺高，总体来说非常满意。",
    "价格实惠，基本还可以 宾馆反馈 2008年4月17日 ： 希望下次再入住本酒店。",
    "这是什么服务？！太让人失望了。。。实在无语。。。",
    "不仅画面清晰，而且运行非常流畅，爱不释手！",
    "一点也不好用，根本不值得买，后悔死了。",
    "",
    "   ",
    "这家店",
    "123",
    "一般般吧，说不上好也说不上差。",
    "物流很快，包装完好，但是商品有划痕，客服处理很慢，比较遗憾。",
    "虽然价格有点贵，不过质量确实过硬，物有所值！",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_python_js_parity() -> None:
    cases = list(PARITY_CASES)
    dev_path = ROOT / "data" / "dev.jsonl"
    if dev_path.exists():
        # Also verify parity on first 200 real dev reviews when dataset is present
        with dev_path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= 200:
                    break
                cases.append(json.loads(line)["text"])

    node_script = (
        "const fs = require('fs');"
        "const { HL_RAW_RULES } = require('./docs/rules_data.js');"
        "const { classifyText } = require('./docs/classifier.js');"
        "const cases = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "const out = cases.map(t => {"
        "  const r = classifyText(t, HL_RAW_RULES);"
        "  return { label: r.label, score: r.score, hits: r.hits.length, sentiment: r.sentiment, abstained: r.abstained };"
        "});"
        "process.stdout.write(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "-e", node_script],
        input=json.dumps(cases, ensure_ascii=False),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    js_results = json.loads(proc.stdout)
    assert len(js_results) == len(cases)

    for idx, (text, js_r) in enumerate(zip(cases, js_results, strict=True)):
        py_r = classify(text)
        assert py_r.label == js_r["label"], f"Label mismatch on case #{idx}: {text[:40]!r}"
        assert abs(py_r.score - js_r["score"]) < 1e-6, (
            f"Score mismatch on case #{idx}: py={py_r.score} js={js_r['score']}"
        )
        assert len(py_r.hits) == js_r["hits"], f"Hits count mismatch on case #{idx}"
        assert py_r.sentiment == js_r["sentiment"], f"Sentiment mismatch on case #{idx}"
        assert py_r.abstained == js_r["abstained"], f"Abstain mismatch on case #{idx}"
