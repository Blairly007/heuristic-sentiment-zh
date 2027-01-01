"""Command-line interface for heuristic_sentiment_zh."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from heuristic_sentiment_zh.classifier import classify


def format_prediction(
    text: str,
    top_k: int = 8,
    mode: str = "full",
    force_binary: bool = False,
    bias: float | None = None,
    target_prior: float | None = None,
) -> str:
    pred = classify(
        text, mode=mode, abstain=not force_binary, bias=bias, target_prior=target_prior
    )
    label_txt = "无法判断" if pred.abstained else f"label={pred.label}"
    lines = [
        f"判断: {pred.sentiment} ({label_txt}, score={pred.score:+.2f})"
        + (f" [弃权原因: {pred.abstain_reason}]" if pred.abstained else ""),
        "说明: score 是规则加权总分，>=0 判正面；它不是概率，也没有做过概率校准。",
    ]
    sorted_hits = sorted(pred.hits, key=lambda h: abs(h.contribution), reverse=True)[:top_k]
    if sorted_hits:
        lines.append("触发规则 (按贡献度排序):")
        for h in sorted_hits:
            tag_str = f" [{', '.join(h.tags)}]" if h.tags else ""
            lines.append(f"  - {h.term!r}: {h.contribution:+.2f} (基础权重 {h.base_weight:+.2f}){tag_str}")
    else:
        lines.append("触发规则: 无命中（使用默认偏置）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="heuristic_sentiment_zh",
        description="基于启发式学习（Heuristic Learning）的中文评论情感判断器",
    )
    parser.add_argument("text", nargs="?", help="待判断的中文评论文本")
    parser.add_argument("--file", "-f", type=Path, help="从文本文件逐行读取评论并判断")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出（含触发规则）")
    parser.add_argument(
        "--rules-only",
        action="store_true",
        help="只用手工启发式规则和手工词表，不使用从 train 计数学到的 n-gram 权重表",
    )
    parser.add_argument(
        "--force-binary",
        action="store_true",
        help="关闭弃权：即使没有证据或分数接近 0，也强制输出正面/负面",
    )
    parser.add_argument(
        "--bias",
        type=float,
        default=None,
        help="初始分（full 默认 -1.50，rules-only 默认 0.0）；换领域时可调整",
    )
    parser.add_argument(
        "--target-prior",
        type=float,
        default=None,
        help="目标领域正类比例 (0,1)：加上 logit(p) - logit(4799/9600) 的先验修正；使用了目标领域信息",
    )
    parser.add_argument("--top-k", type=int, default=8, help="展示贡献度最高的前 K 条规则（默认 8）")
    args = parser.parse_args(argv)

    texts: list[str] = []
    if args.file is not None:
        texts = [line.strip() for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif args.text is not None:
        texts = [args.text]
    elif not sys.stdin.isatty():
        texts = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    else:
        parser.print_help()
        return 1

    mode = "rules_only" if args.rules_only else "full"
    if args.target_prior is not None and not 0.0 < args.target_prior < 1.0:
        parser.error("--target-prior 必须严格介于 0 和 1 之间")
    if args.bias is not None and not math.isfinite(args.bias):
        parser.error("--bias 必须是有限数值")
    if args.json:
        results = [
            classify(
                t,
                mode=mode,
                abstain=not args.force_binary,
                bias=args.bias,
                target_prior=args.target_prior,
            ).to_dict(top_k=args.top_k)
            for t in texts
        ]
        out = results[0] if len(results) == 1 and args.file is None else results
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        for idx, t in enumerate(texts):
            if len(texts) > 1:
                print(f"[{idx + 1}] {t[:60]}")
            print(
                format_prediction(
                    t,
                    top_k=args.top_k,
                    mode=mode,
                    force_binary=args.force_binary,
                    bias=args.bias,
                    target_prior=args.target_prior,
                )
            )
            if idx + 1 < len(texts):
                print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
