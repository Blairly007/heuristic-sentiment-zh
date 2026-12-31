# heuristic-sentiment-zh — 基于启发式学习（Heuristic Learning）的中文评论情感判断器

[![CI](https://github.com/Blairly007/heuristic-sentiment-zh/actions/workflows/ci.yml/badge.svg)](https://github.com/Blairly007/heuristic-sentiment-zh/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**无神经网络、无梯度下降、无预训练模型、零第三方运行时依赖。**
用纯 Python 标准库实现一个可解释的中文评论情感分类器，并附带与 Python 版本逐项 100% 一致的浏览器端静态 Demo。

> **在线体验（GitHub Pages，纯浏览器本地运行，无需后端）**：
> https://blairly007.github.io/heuristic-sentiment-zh/

---

## 什么是 Heuristic Learning（启发式学习）？

启发式学习（Heuristic Learning，简称 HL）源自 OpenAI 研究员翁家翌（Jiayi Weng）的博客 [《Beating Neural Nets with Code》](https://trinkle23897.github.io/beating-neural-nets/)（配套仓库：[Trinkle23897/beating-neural-nets](https://github.com/Trinkle23897/beating-neural-nets)）。核心思路是：

1. 不训练神经网络，也不用梯度下降更新参数；
2. 由编程智能体写出可读的纯代码程序，在开发集（dev）上运行、分析共同错误、修改规则与策略；
3. 只保留在开发集上带来净收益的改动，达到峰值后删减冗余规则；
4. 整个开发过程严格隔离测试集（test），最终在从未见过的测试集上一次性公开验收。

与普通“调用大模型做分类”相比，HL 把探索阶段沉淀成固定代码：推理阶段**零 token 消耗**、单核毫秒级运行、且每一条判断都能精确指出触发了哪些规则。

---

## 为什么选中文评论情感判断？

中文电商与生活服务评论（酒店、数码、图书等）具有非常典型的规则难点：否定词翻转（“不干净”“不太满意”）、转折与让步结构（“虽然房间小，但是服务很好”）、繁体字混杂、商家回复混入原文、以及口语短语覆盖不足。非常适合展示“从简单手工规则出发，通过多轮错误驱动迭代逐步逼近经典机器学习模型”的完整 HL 过程。

数据集采用公开的 **ChnSentiCorp**（[Hugging Face: lansinuote/ChnSentiCorp](https://huggingface.co/datasets/lansinuote/ChnSentiCorp)，train 9,600 / dev 1,200 / test 1,200）。由于原始语料未附带明确的开源再分发许可证，本仓库**不提交数据集文件**，而是提供带 SHA-256 校验和的下载脚本 `scripts/download_data.py`。

---

## 实测成绩（ChnSentiCorp）

以下全部数字均为本地实际运行测得，**测试集在模型最终冻结后仅评测一次**：

| 模型 | Dev 准确率 (1,200) | Test 准确率 (1,200) | Test F1 | 运行时依赖 | 核心代码 / 规则体积 | 单核推理速度 |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 多数类基线（参考下界） | 50.58% (607) | 49.33% (592) | — | 无 | — | — |
| `MultinomialNB` char(1-3)（参考基线） | 85.83% (1030) | 85.58% (1027) | — | scikit-learn + scipy + numpy | 依赖完整向量器 | — |
| **本项目 HL 分类器** | **88.75% (1065)** | **88.33% (1060)** | **88.65%** | **纯 Python 标准库** | **235 行 (9.4 KiB) + 9,997 条规则 (159.4 KiB)** | **~7,176 条/秒 (0.139 ms/条)** |
| `LogisticRegression` TF-IDF char(1-3)（参考基线） | 90.58% (1087) | 91.67% (1100) | — | scikit-learn + scipy + numpy | L-BFGS 数值优化 | — |

说明：
- HL 分类器中的 9,997 条 n-gram 权重表由 `scripts/mine_rules.py` 仅在 `train.jsonl` 上通过**纯文档频次计数 + 闭式平滑对数几率（Log-Odds）**生成，**不使用梯度下降或神经网络**，相当于翁家翌实验中程序从训练数据积累的统计数据表。
- Dev（88.75%）到 Test（88.33%）仅相差 0.42%，无明显过拟合；在纯标准库、完全可解释的前提下，测试集超过 `MultinomialNB` **+2.75%**，与使用 L-BFGS 数值优化的 `LogisticRegression` 差距为 3.34%。

---

## HL 迭代摘要（8 轮完整记录见 [experiments/iteration_log.md](experiments/iteration_log.md)）

| 轮次 | 核心改动 | Dev 准确率 | 相对上轮变化 |
| --- | --- | ---: | ---: |
| Round 0 | 80 词手工正负词表基线 | 65.42% (785/1200) | — |
| Round 1 | 子句切分 + 否定窗口翻转 + 双重否定 | 69.50% (834/1200) | +49 条 |
| Round 2 | 程度副词 + 转折/让步/总结子句加权 + 标点规则 | 70.25% (843/1200) | +9 条 |
| Round 3 | 酒店/数码/图书/电商领域手工短语扩充 | 73.17% (878/1200) | +35 条 |
| Round 4 | 纯计数挖掘 `train` 字符 1–4 gram 对数几率表 | 86.33% (1036/1200) | +158 条 |
| Round 5 | 繁体归一化 + 长度加权 + 接入结构化子句引擎（修复 `没想到/迫不及待` 误翻） | 87.83% (1054/1200) | +18 条 |
| Round 6–7 | 剥离 `宾馆反馈/酒店反馈` 商家回复 + 覆盖单字归零（防 `错别字` 泄漏）+ 决策偏置校准 | 88.83% (1066/1200) | +12 条 |
| Round 8 | 权重 2 位量化 + 剪枝 `|w|<0.30` + 确定性排序（冻结版本） | **88.75% (1065/1200)** | 确定性冻结 |

**组件消融验证（Dev）**：关闭偏置校准（-10 条）、关闭子串衰减（-9 条）、关闭覆盖单字归零（-5 条）、关闭否定翻转（-5 条）、关闭转折/让步/总结加权（-1 条）。

---

## 快速使用

### 1. 安装（无需任何第三方运行时依赖）

```bash
git clone https://github.com/Blairly007/heuristic-sentiment-zh.git
cd heuristic-sentiment-zh
pip install -e .
```

### 2. 命令行体验（CLI）

```bash
python -m heuristic_sentiment_zh "这家酒店很干净，前台服务也热情，下次还会来住！"
```

输出示例：

```text
判断: 正面 (label=1, score=+17.71, confidence=98.8%)
触发规则 (按贡献度排序):
  - '下次还会': +3.64 (基础权重 +3.64)
  - '次还会': +2.34 (基础权重 +3.35) [子串衰减]
  - '很干净': +2.33 (基础权重 +2.33)
  - '还会来住': +2.01 (基础权重 +2.01)
```

也支持 JSON 输出、文件批处理与标准输入：

```bash
python -m heuristic_sentiment_zh --json "本来以为不错，结果隔音太差了，不会再住了。"
zh-sentiment --file reviews.txt
echo "物有所值，强烈推荐" | zh-sentiment
```

### 3. Python API

```python
from heuristic_sentiment_zh import classify

res = classify("虽然房间有点小，但是非常干净整洁，总体来说很满意。")
print(res.sentiment, res.score, res.confidence)
for hit in sorted(res.hits, key=lambda h: abs(h.contribution), reverse=True)[:5]:
    print(hit.term, round(hit.contribution, 2), hit.tags)
```

---

## 完整复现步骤

```bash
# 1. 安装开发依赖（pytest, ruff, pyarrow, scikit-learn）
pip install -e ".[dev]"

# 2. 下载 ChnSentiCorp 并自动验证 SHA-256 校验和
python scripts/download_data.py

# 3. 从 train.jsonl 重新计数挖掘规则并同步生成 Python 与 JS 规则表
python scripts/mine_rules.py

# 4. 在 dev 与 test 上评测 HL 分类器及推理速度
python scripts/evaluate.py --split dev
python scripts/evaluate.py --split test

# 5. 运行参考基线对比（Majority / MultinomialNB / LogisticRegression）
python scripts/baselines.py --split test

# 6. 运行代码检查、单元测试、Python/JS 一致性测试与基准回归测试
ruff check src tests scripts
pytest
```

---

## 诚实的局限性

1. **领域偏移（Domain Shift）**：规则表计数来自 ChnSentiCorp（以酒店、笔记本电脑、图书评论为主）。迁移到餐饮外卖、影视剧评、微博/X 社交媒体短评时，领域特有表达与网络新梗的准确率会下降，需要用目标领域少量标注数据重新计数或补充规则。
2. **反讽与阴阳怪气**：如“真是太棒了，等了两小时才上菜”这类字面全正、语义全负的反讽句，纯局部 n-gram 与句法规则难以稳定识别。
3. **极短或中性描述**：不含明显评价词的客观陈述句（如“周二下单周五发货”）容易落入默认偏置附近。
4. **上限边界**：与经 L-BFGS 数值优化的 TF-IDF 逻辑回归（91.67%）及现代中文预训练语言模型相比，纯计数 + 启发式规则在特征联合加权上仍有明显差距；它的优势在于**零依赖、极小体积、可审计、可按需直接改一条规则修复线上误判**。

---

## English Summary

**heuristic-sentiment-zh** is a pure Python stdlib Chinese review sentiment classifier built via **Heuristic Learning** (inspired by Jiayi Weng's *Beating Neural Nets with Code*): no neural networks, no gradient descent, no pretrained embeddings, and zero third-party runtime dependencies. Through 8 error-driven iterations on ChnSentiCorp `train`/`dev` (with `test` strictly held out until frozen), it reaches **88.75% dev** and **88.33% test** accuracy (F1 **88.65%**) at **~7,176 reviews/sec** on a single CPU core, beating a `MultinomialNB` char n-gram baseline (85.58% test) while remaining fully explainable. Includes an interactive client-side web demo (`docs/`) verified for 100% Python/JS prediction parity.

## License

MIT License — see [LICENSE](LICENSE).
