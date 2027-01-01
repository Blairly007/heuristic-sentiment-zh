# heuristic-sentiment-zh — 中文评论情感判断器（手写启发式结构 + 计数学习的 n-gram 权重表）

[![CI](https://github.com/Blairly007/heuristic-sentiment-zh/actions/workflows/ci.yml/badge.svg)](https://github.com/Blairly007/heuristic-sentiment-zh/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

一个可解释的中文评论情感分类器，推理只用 Python 标准库，并附带与 Python 版本逐项一致的浏览器端静态 Demo。

> **在线体验（GitHub Pages，浏览器本地运行）**：https://blairly007.github.io/heuristic-sentiment-zh/

---

## 先说清楚：这个系统由两部分组成

1. **手写启发式结构（没有从标签统计中学习参数）**：子句切分、否定窗口翻转（不/没/并不…）、程度副词、转折/让步/总结子句加权、标点规则、繁体转简体、剥离评论末尾的商家回复。rules-only 模式还使用一份**手写情感词表**（正面 114 个、负面 139 个，共 253 个，权重只有 ±1 或 ±1.2）。
2. **统计学习得到的 n-gram 权重表（9,997 条）**：由 `scripts/mine_rules.py` 在 ChnSentiCorp **训练集**上统计每个字符 1–4 gram 在正面/负面评论中的文档频次，计算闭式平滑对数几率（log-odds）。这属于**朴素贝叶斯一族的经典机器学习**：权重是从带标签数据里学出来的参数，只是用闭式计数代替了梯度下降。

因此，“无神经网络、无梯度下降、无预训练向量”是真的；如果说成“没有训练、纯规则”，那是不对的。v1.0.0 的 README 和 Demo 有“纯规则 + 计数挖掘”之类容易让人误解的说法，本版已改正。

## 对评审意见的回应

评审指出：Round 4 从 73.17% 跳到 86.33%，靠的是计数挖掘的 n-gram 对数几率权重，本质是经典统计学习；手写启发式只把准确率从约 65% 提到约 73%。**这个判断成立。** 为了直接量化，本版加入了不使用权重表的 `--rules-only` 模式：

| 配置 | Dev 准确率 | ChnSentiCorp Test 准确率 |
| --- | ---: | ---: |
| rules-only（手写结构 + 手写词表，不用权重表） | 73.25% (879/1200) | 74.00% (888/1200) |
| full（手写结构 + 计数学习的 n-gram 权重表） | 88.75% (1065/1200) | 88.33% (1060/1200) |

也就是说，在 test 上 full 比 rules-only 高 14.33 个百分点，这部分提升来自统计学习的权重表，而不是手写规则。本项目展示的是“手写启发式 + 经典计数模型”的组合，**不能作为“手写代码本身能替代训练”的证据**。

另外三点评审意见的处理：
- 只验证了同分布泛化 → 新增外卖、豆瓣影评两个跨领域评测（见下）。
- “confidence 98.8%”是未校准的 sigmoid → 已从 CLI、JSON 和网页中移除，只显示 score，并公开可靠性分析（见“分数与可靠性”）。
- 只有一个 commit，迭代记录不可审计 → 从本次修改开始每个改动单独提交；所有保留集评测都经过会写日志的 harness（见“可审计性”）。

---

## 什么是 Heuristic Learning（启发式学习）？

启发式学习（HL）源自翁家翌（Jiayi Weng）的博客 [《Beating Neural Nets with Code》](https://trinkle23897.github.io/beating-neural-nets/)（配套仓库：[Trinkle23897/beating-neural-nets](https://github.com/Trinkle23897/beating-neural-nets)）：不训练神经网络，由编程者/编程智能体写程序，在开发集上运行、分析错误、修改程序，只保留有改进的版本，最后在隔离的测试集上验收一次。需要说明的是，翁家翌的 ImageNet 程序本身也带有从训练数据得到的统计量（博客中为 62.18 MiB 权重）；“学习到的数据”与“手写规则”应当分开描述，本项目也按这个原则分开报告。

## 数据

- **ChnSentiCorp**（[lansinuote/ChnSentiCorp](https://huggingface.co/datasets/lansinuote/ChnSentiCorp)，train 9,600 / dev 1,200 / test 1,200）。许可证不明确，不提交数据，`scripts/download_data.py` 下载并校验 SHA-256。
- **waimai_10k** 外卖评论（[XiangPan/waimai_10k](https://huggingface.co/datasets/XiangPan/waimai_10k)，与 SophonPlus/ChineseNlpCorpus 中的 waimai_10k 相同；11,987 条，正面 4,000 / 负面 7,987）。数据卡未声明许可证，不提交。
- **豆瓣电影短评 DMSC**（[BerlinWang/DMSC](https://huggingface.co/datasets/BerlinWang/DMSC)，数据卡标注 apache-2.0；为稳妥仍不提交）。标签映射在任何评测之前固定：Star 1–2 → 负面，Star 4–5 → 正面，Star 3 丢弃（474,559 条），空评论丢弃 2 条，重复文本保留。得到 1,650,495 条（正面 1,279,891 / 负面 370,604，正面占 77.55%）。
- 跨领域下载脚本：`scripts/download_cross_domain.py`（SHA-256 校验，导出文件的 SHA-256 写入 `data/cross/manifest.json`）。

---

## ChnSentiCorp 实测成绩

准确率为**强制二分类**准确率（不含弃权）。所有模型只在 ChnSentiCorp train 上训练/计数。

| 模型 | Dev (1,200) | Test (1,200) | Test macro-F1 |
| --- | ---: | ---: | ---: |
| 多数类基线 | 50.58% (607) | 49.33% (592) | 0.3304 |
| rules-only（仅手写规则） | 73.25% (879) | 74.00% (888) | 0.7324 |
| MultinomialNB char(1-3)，原始文本 | 85.83% (1030) | 85.58% (1027) | 0.8554 |
| MultinomialNB char(1-4)，原始文本 | 86.25% (1035) | 85.92% (1031) | 0.8582 |
| MultinomialNB char(1-4)，与本系统相同的预处理 | 87.08% (1045) | 86.00% (1032) | 0.8590 |
| **full（手写结构 + 计数权重表）** | **88.75% (1065)** | **88.33% (1060)** | **0.8832** |
| LogisticRegression TF-IDF char(1-3)，原始文本 | 90.58% (1087) | 91.67% (1100) | 0.9167 |
| LogisticRegression TF-IDF char(1-4)，原始文本 | 90.58% (1087) | 91.58% (1099) | 0.9158 |
| LogisticRegression TF-IDF char(1-4)，相同预处理 | 91.00% (1092) | 91.42% (1097) | 0.9141 |

“相同预处理”指繁体转简体 + 剥离末尾商家回复，与 full 模式一致。更公平的基线并没有缩小与逻辑回归的差距。

体积：`classifier.py` 385 行 / 15,968 字节（含 rules-only 与弃权逻辑；v1.0.0 时为 235 行 / 9,596 字节）；手写词表 `hand_rules.py` 77 行 / 5,269 字节；计数权重表 `rules_data.py` 163,237 字节（9,997 条）。

## 跨领域评测（未在这些数据上做任何调参）

| 模型 | 外卖 waimai_10k 准确率 | 外卖 macro-F1 | 豆瓣 DMSC 准确率 | 豆瓣 macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| 多数类（按 ChnSentiCorp train 多数类 = 负面） | 66.63% | 0.3999 | 22.45% | 0.1834 |
| rules-only | 58.35% | 0.5825 | 78.70% | 0.6338 |
| full | 82.15% | 0.7873 | 65.54% | 0.6130 |
| MultinomialNB char(1-3) | 79.75% | 0.7850 | 76.88% | 0.6612 |
| MultinomialNB char(1-4) + 相同预处理 | 77.81% | 0.7683 | 77.66% | 0.6550 |
| LogisticRegression TF-IDF char(1-3) | 81.86% | 0.7874 | 57.69% | 0.5584 |
| LogisticRegression TF-IDF char(1-4) + 相同预处理 | 81.57% | 0.7843 | 58.16% | 0.5611 |

怎么读这张表：
- **外卖**：full 82.15%，与 LR 的 81.86% 基本持平；rules-only 只有 58.35%，低于多数类 66.63%。
- **豆瓣影评**：full 掉到 65.54%，低于 NB（76.88%）和 rules-only（78.70%）。但类别不平衡（正面 77.55%）：rules-only 大量预测正面（TP 1,183,209 / TN 115,721），full 大量预测负面（FN 465,878）。按 macro-F1 看，full 0.6130 与 rules-only 0.6338 接近，NB 最高（0.6612）。
- 结论：跨领域表现取决于领域和类别分布，full 并没有稳定优于经典基线。

### Issue #2：豆瓣上 full 模式大批预测为负（偏置 / 先验修正）

**诊断（全部为实际运行，记录在 `experiments/test_access_log.jsonl`）：**

- 豆瓣 full 默认设置下，预测为正面的比例只有 55.55%，而真实正类比例是 77.55%。FN = 465,878。
- 分数分布被压缩：豆瓣 full 的正类样本 score 中位数只有 1.42，负类中位数 -1.50；相比之下 ChnSentiCorp test 上分别是 20.07 和 -10.32。豆瓣短评很短，命中的 n-gram 少，初始偏置 -1.50 在总分里占的比重就大。全部样本的 score 第 25 百分位正好是 -1.50，说明大量样本几乎没有命中。
- 把初始偏置从 -1.50 改为 0.0（相当于判定阈值从 0 移到 -1.50）：豆瓣 macro-F1 从 0.6130 升到 0.6751。
- 解析先验修正 `delta = logit(p_target) - logit(p_source)`，其中 `p_source = 4799/9600`，豆瓣 `p_target = 1279891/1650495 = 0.7755`，delta = +1.240：macro-F1 为 0.6648。
- 在豆瓣标签上做的“事后最优”阈值扫描（只用于诊断，使用了豆瓣标签）：按 macro-F1 最优的阈值是 -2.0，即 bias = +0.5，macro-F1 0.6721；bias = +1.5 时 macro-F1 0.6377。
- 所以“偏置方向反了”只解释了一部分。-1.50 这个偏置是在 ChnSentiCorp dev 上调出来的，去掉它确实能大幅减少豆瓣上的 FN；但豆瓣上的分数本身区分度也更弱，而且 rules-only 在豆瓣上预测正面的比例是 87.13%，它的高准确率部分来自“倾向预测正面”恰好符合豆瓣的类别比例。

**实现：** `SentimentClassifier(bias=..., target_prior=...)`，CLI 为 `--bias` 和 `--target-prior`，网页 Demo 也有对应输入框。起始分 = bias + delta。full 模式默认 bias = -1.50，rules-only 默认 bias = 0.0，默认不做先验修正，因此默认行为与之前完全相同。弃权判断使用加上偏置之后的 |score|，所以改偏置也会改变哪些样本被判为“无法判断”；没有任何规则命中的文本仍然弃权。

**前后对照（full 模式，强制二分类）：**

| 设置 | 目标域信息 | ChnSentiCorp test 准确率 | ChnSentiCorp test macro-F1 | ChnSentiCorp test FN | 外卖准确率 | 外卖 macro-F1 | 外卖 FN | 豆瓣准确率 | 豆瓣 macro-F1 | 豆瓣 FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认 bias = -1.50（修复前 = 修复后默认） | 零样本，不用目标域信息 | 88.33% | 0.8832 | 61 | 82.15% | 0.7873 | 1480 | 65.54% | 0.6130 | 465,878 |
| bias = 0.0 | 参数本身不用目标域信息；但“推荐在豆瓣上用 0”是看过豆瓣结果后决定的 | 86.42% | 0.8637 | 53 | 80.33% | 0.7898 | 705 | 77.51% | 0.6751 | 182,518 |
| 先验修正，使用各数据集自身的正类比例 | 用了目标域的 1 个标量（正类比例），不是零样本 | 88.25% | 0.8824 | 61 | 80.80% | 0.7598 | 1843 | 74.38% | 0.6648 | 265,463 |
| rules-only（参照） | 零样本 | 74.00% | 0.7324 | 63 | 58.35% | 0.5825 | 209 | 78.70% | 0.6338 | 96,682 |

先验修正使用的正类比例：豆瓣 1279891/1650495，外卖 4000/11987，ChnSentiCorp test 608/1200。

**取舍：**
- 默认值保持 -1.50，ChnSentiCorp test 仍为 88.33%，没有回退。
- bias = 0.0 在豆瓣上效果最好（macro-F1 0.6751，FN 从 465,878 降到 182,518），但它让 ChnSentiCorp test 降到 86.42%，外卖准确率从 82.15% 降到 80.33%。它不是一个对所有领域都更好的默认值，只适合作为换领域时的可选项。
- 先验修正用到了目标域的正类比例，因此修正后的豆瓣结果不能再称为零样本跨领域结果。它在豆瓣上的 macro-F1（0.6648）低于直接设 bias = 0.0，在外卖上 macro-F1 也下降（0.7873 → 0.7598）。
- 调整后，豆瓣 full 的 macro-F1（bias = 0.0 时 0.6751，先验修正时 0.6648）高于 rules-only 的 0.6338；但按准确率看，rules-only 的 78.70% 仍略高于 bias = 0.0 的 77.51%。

## 弃权（无法判断）

当没有任何规则命中，或 full 模式下 |score| < 1.0 时，输出“无法判断”（label = -1）。阈值只在 dev 上选：在 {0, 0.5, 1, 1.5, 2, 3, 4} 中取满足 dev 覆盖率 ≥ 95% 的最大值，full 为 1.0；rules-only 没有任何正阈值能保持 95% 覆盖率，所以只在无证据时弃权。选择过程见 `experiments/abstain_dev_selection.json`。空字符串、纯空白、无命中的文本都会弃权。`--force-binary` 可关闭弃权。

| 数据集 | 模式 | 覆盖率 | 已回答样本上的准确率 | 强制二分类准确率 |
| --- | --- | ---: | ---: | ---: |
| dev | full | 96.50% (1158/1200) | 89.98% | 88.75% |
| dev | rules-only | 86.50% (1038/1200) | 79.29% | 73.25% |
| ChnSentiCorp test | full | 96.42% (1157/1200) | 89.28% | 88.33% |
| ChnSentiCorp test | rules-only | 86.92% (1043/1200) | 79.10% | 74.00% |
| 外卖 | full | 82.91% | 87.11% | 82.15% |
| 豆瓣 DMSC | full | 73.15% | 73.74% | 65.54% |

## 分数与可靠性

CLI、JSON 和网页只输出 **score**（规则加权总分，≥ 0 判正面）。score 不是概率。v1.0.0 显示的 confidence = sigmoid(|score| / 4) 从未校准，现已移除；Python 对象里保留为 `confidence_proxy`，仅供可靠性分析。

可靠性按 P(正面) 计算，15 个等宽分箱（`experiments/reliability.png`、`experiments/calibration_report.json`）：

| 模式 | 映射 | Dev ECE | Test ECE | Test NLL |
| --- | --- | ---: | ---: | ---: |
| full | 旧 sigmoid(score/4) | 0.0474 | 0.0630 | 0.3584 |
| full | 温度缩放（dev 上按 NLL 拟合，T=7.1823） | 0.0644 | 0.0591 | 0.3218 |
| full | Platt 缩放（dev 上拟合，a=0.13792, b=-0.20852） | 0.0584 | 0.0503 | 0.3152 |
| rules-only | 旧 sigmoid(score/4) | 0.1720 | 0.1622 | 0.5584 |
| rules-only | Platt 缩放（dev 上拟合） | 0.0481 | 0.0456 | 0.4858 |

注意：Platt 缩放会移动 0.5 判定边界（full 在 dev 上对应 score≈1.51），与 score ≥ 0 的判定不一致，所以没有把它接进输出。full 的温度缩放在 dev 上反而让 ECE 变差。因此本项目不输出任何概率。

## 训练集与 dev/test 的重复

归一化方式：繁转简，只保留字母、数字和汉字。near-duplicate 指字符 3-gram Jaccard ≥ 0.8（不含完全相同者）。

| 划分 | 与 train 完全重复 | 其中 train 标签冲突 | 与 train 近似重复 |
| --- | ---: | ---: | ---: |
| dev | 342 / 1200 | 8 | 5 |
| test | 335 / 1200 | 6 | 2 |

test 去掉这 337 条重复后剩 863 条：full 准确率 89.69% (774/863)，rules-only 76.25% (658/863)。去掉重复后准确率反而略高，说明重复样本并没有抬高 test 成绩；但这是数据集本身的问题，复现和比较时应当知道。见 `experiments/duplicate_audit.json`。

## 压力测试样例

这些样例没有用于调参。输出为实际运行结果（`experiments/stress_results.json`）。

| 评论 | 预期 | full 输出 | full score | rules-only 输出 | rules-only score |
| --- | --- | --- | ---: | --- | ---: |
| 真是太棒了，等了三个小时才上菜。 | 负面（反讽） | 负面 | -7.49 | 正面 | +1.30 |
| 不是不好，而是没有想象中那么好。 | 负面 | 负面 | -2.20 | 正面 | +2.15 |
| 以前很好，现在一点也不好。 | 负面 | 负面 | -3.69 | 正面 | +0.15 |
| 好是好，就是价格贵得离谱。 | 负面 | 负面 | -1.35 | 正面 | +2.00 |
| 差点以为这次又要踩雷，结果意外满意。 | 正面 | 无法判断（弃权；不弃权时为正面） | +0.66 | 正面 | +0.50 |
| 这家店可太刑了。 | 模糊 / 网络负面俚语 | 负面 | -1.92 | 无法判断（无命中） | +0.00 |

full 在前四条上与预期一致，但这只是 6 条人工样例，不能说明反讽问题已经解决。“这家店可太刑了”的 full 负面结果只来自单字“太”（-0.42），并不是识别了“刑”这个俚语。

---

## HL 迭代摘要（8 轮记录见 [experiments/iteration_log.md](experiments/iteration_log.md)）

| 轮次 | 核心改动 | Dev 准确率 |
| --- | --- | ---: |
| Round 0 | 80 词手工正负词表基线 | 65.42% (785/1200) |
| Round 1 | 子句切分 + 否定窗口翻转 + 双重否定 | 69.50% (834/1200) |
| Round 2 | 程度副词 + 转折/让步/总结子句加权 + 标点规则 | 70.25% (843/1200) |
| Round 3 | 领域手工短语扩充 | 73.17% (878/1200) |
| Round 4 | **引入从 train 计数得到的字符 1–4 gram 对数几率表（统计学习）** | 86.33% (1036/1200) |
| Round 5 | 繁体归一化 + 长度加权 + 接入结构化子句引擎 | 87.83% (1054/1200) |
| Round 6–7 | 剥离商家回复 + 覆盖单字归零 + 决策偏置校准 | 88.83% (1066/1200) |
| Round 8 | 权重量化 + 剪枝 + 确定性排序 | 88.75% (1065/1200) |

## 可审计性

- **Round 0–8 是自述记录**：v1.0.0 只有一个 commit，原始探索脚本没有提交，无法从 git 历史验证当时 test 只被评测过一次。
- 从本次修改开始，每个改动单独提交。
- `scripts/eval_harness.py` 是评测保留集（ChnSentiCorp test、外卖、豆瓣）的唯一入口；`scripts/duplicate_audit.py` 和 `scripts/calibration_report.py` 也会读取 test，并各自写入日志。每次访问都会向 [`experiments/test_access_log.jsonl`](experiments/test_access_log.jsonl) 追加一行：UTC 时间、git commit、工作区是否有未提交改动、数据集及其 SHA-256、配置和结果。
- `tests/test_eval_audit.py` 会检查其他源码文件是否引用保留集文件名，并检查旧评测脚本拒绝 `--split test`。
- 局限：日志是普通文件，拥有仓库写权限的人可以改写；它能让访问有迹可循，但不能防止蓄意篡改。日志中的 commit 是运行时的 HEAD，运行时若有未提交改动会标记 `git_dirty: true`。

---

## 快速使用

```bash
git clone https://github.com/Blairly007/heuristic-sentiment-zh.git
cd heuristic-sentiment-zh
pip install -e .

python -m heuristic_sentiment_zh "这家酒店很干净，前台服务也热情，下次还会来住！"
python -m heuristic_sentiment_zh --rules-only "这家酒店很干净"
python -m heuristic_sentiment_zh --json ""
python -m heuristic_sentiment_zh --force-binary ""
python -m heuristic_sentiment_zh --bias 0 "这家酒店很干净"
python -m heuristic_sentiment_zh --target-prior 0.7755 "这家酒店很干净"
python scripts/eval_harness.py --dataset douban-dmsc --config full --bias 0.0
```

输出示例：

```text
判断: 正面 (label=1, score=+17.71)
说明: score 是规则加权总分，>=0 判正面；它不是概率，也没有做过概率校准。
触发规则 (按贡献度排序):
  - '下次还会': +3.64 (基础权重 +3.64)
  ...
```

## 复现

```bash
pip install -e ".[dev]"
pip install matplotlib   # 仅用于绘制可靠性图
python scripts/download_data.py
python scripts/download_cross_domain.py
python scripts/mine_rules.py

python scripts/eval_harness.py --dataset chnsenticorp-dev --config full
python scripts/eval_harness.py --dataset chnsenticorp-test --config full
python scripts/eval_harness.py --dataset chnsenticorp-test --config rules_only
python scripts/eval_harness.py --dataset waimai --config lr14_prep
python scripts/eval_harness.py --dataset douban-dmsc --config nb
python scripts/duplicate_audit.py
python scripts/calibration_report.py
python scripts/stress_test.py

ruff check src tests scripts
pytest
```

---

## 局限性

1. **主要提升来自统计学习**：见上文评审回应。
2. **领域偏移**：跨领域结果不稳定，豆瓣上 full 低于 NB。
3. **反讽与复杂否定**：rules-only 在压力样例前四条全部判错；full 在这几条上判对，但样本太少，不能据此下结论。
4. **数据重复**：test 中有 335 条与 train 完全重复。
5. **score 不是概率**，不要当作置信度使用。
6. 与 TF-IDF 逻辑回归相比，ChnSentiCorp test 上仍低约 3.3 个百分点。

## English Summary

The system combines (a) hand-written heuristic structure (negation, contrast, degree, normalization, merchant-reply stripping; plus a hand lexicon in rules-only mode) and (b) a 9,997-entry character n-gram log-odds table counted from the ChnSentiCorp training labels — classical Naive-Bayes-family statistical learning, not gradient descent. It uses no neural networks, but it is trained. Rules-only reaches 73.25% dev / 74.00% test; the full system reaches 88.75% dev / 88.33% test. Cross-domain (no tuning): waimai full 82.15% vs LR 81.86%; Douban DMSC full 65.54% vs NB 76.88%. The old "confidence" was an uncalibrated sigmoid and has been removed; only the score is shown. Rounds 0–8 are self-reported; later evaluations are logged by `scripts/eval_harness.py`.

## License

MIT License — see [LICENSE](LICENSE).
