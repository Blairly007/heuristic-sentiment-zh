"""Pure Python stdlib Heuristic Learning Chinese review sentiment classifier.

No neural networks, no gradient descent, no pretrained embeddings, and no third-party
runtime dependencies. Every prediction returns the fired rules and their exact score
contributions for full explainability.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from heuristic_sentiment_zh.calibration import legacy_prob_positive
from heuristic_sentiment_zh.hand_rules import (
    DEGREE_MILD,
    DEGREE_STRONG,
    DOUBLE_NEG,
    NEG_WORDS_R3,
    hand_weights,
)
from heuristic_sentiment_zh.rules_data import get_ngram_weights

# Common Traditional -> Simplified character pairs observed in Chinese reviews
T2S_MAP: dict[str, str] = {
    "這": "这", "為": "为", "來": "来", "時": "时", "對": "对", "會": "会",
    "說": "说", "裡": "里", "們": "们", "後": "后", "發": "发", "經": "经",
    "開": "开", "關": "关", "過": "过", "問": "问", "個": "个", "學": "学",
    "點": "点", "機": "机", "還": "还", "從": "从", "動": "动", "實": "实",
    "當": "当", "現": "现", "體": "体", "樣": "样", "長": "长", "見": "见",
    "給": "给", "總": "总", "無": "无", "應": "应", "進": "进", "業": "业",
    "種": "种", "與": "与", "條": "条", "話": "话", "覺": "觉", "讓": "让",
    "錯": "错", "買": "买", "賣": "卖", "貴": "贵", "舊": "旧", "髒": "脏",
    "壞": "坏", "爛": "烂", "難": "难", "滿": "满", "歡": "欢", "樂": "乐",
    "薦": "荐", "評": "评", "價": "价", "務": "务", "態": "态", "環": "环",
    "間": "间", "廳": "厅", "館": "馆", "電": "电", "設": "设", "網": "网",
    "訊": "讯", "號": "号", "線": "线", "書": "书", "頁": "页", "裝": "装",
    "訂": "订", "紙": "纸", "質": "质", "譯": "译", "邏": "逻", "輯": "辑",
    "閱": "阅", "讀": "读", "購": "购", "貨": "货", "運": "运", "廠": "厂",
    "優": "优", "顯": "显", "鍵": "键", "盤": "盘", "螢": "萤", "風": "风",
    "熱": "热", "聲": "声", "響": "响", "統": "统", "驅": "驱", "驚": "惊",
    "遺": "遗", "騙": "骗", "厭": "厌", "氣": "气", "憤": "愤", "語": "语",
    "極": "极", "並": "并", "較": "较", "雖": "虽", "結": "结", "標": "标",
    "廣": "广", "東": "东", "納": "纳", "調": "调", "於": "于", "衛": "卫",
}
_T2S_TRANS = str.maketrans(T2S_MAP)

CLAUSE_SPLIT_RE = re.compile(r"[，。！？；、,.!?;\n\r~～…\s]+")
REPLY_RE = re.compile(r"(宾馆反馈|酒店反馈|商家回复|店家回复)\s*\d{4}.*$")

# Structural discourse cues (developed through dev error analysis)
CONTRAST_HEADS = (
    "但是", "不过", "可是", "然而", "唯独", "唯一不足", "唯一缺点",
    "遗憾的是", "结果", "居然", "竟然", "却",
)
CONCESSIVE_HEADS = ("虽然", "尽管", "虽说", "固然", "本来以为", "原本以为")
CONTRAST_HEADS_R3 = CONTRAST_HEADS + ("就是", "只是", "可惜")
SUMMARY_HEADS = (
    "总的来说", "总体来说", "总体而言", "总之", "综上所述", "总体看", "总体上", "总而言之",
)
NEG_EXEMPT = (
    "没想到", "想不到", "迫不及待", "不可多得", "不错", "不愧", "不仅", "不但",
    "不管", "不论", "无论", "不用说", "不得不", "无不", "没有不", "爱不释手",
    "百看不厌", "赞不绝口", "不虚此行", "物有所值", "不亦乐乎", "不厌其烦",
    "不二之选", "不赖", "不贵",
)
NEG_PREFIX = (
    "不是", "并不", "并非", "没有", "不太", "不够", "不能", "不再", "毫无", "难以",
    "一点也不", "一点都不", "根本不", "完全不", "不算", "不怎么", "不大", "不", "没",
)

# Tuned heuristic parameters (calibrated on dev split; frozen before test evaluation)
SUB_DECAY = 0.70
UNIGRAM_SUB_DECAY = 0.00
CONTRAST_MULT = 1.35
AFTER_CONTRAST_MULT = 1.10
CONCESSIVE_MULT = 0.75
SUMMARY_MULT = 1.45
NEG_FLIP_SCALE = 0.85
DECISION_BIAS = -1.50
# Positive rate of ChnSentiCorp train (4799 / 9600), the corpus the n-gram table was counted on.
SOURCE_POSITIVE_RATE = 4799 / 9600

# Abstention: chosen on dev only (see experiments/abstain_dev_selection.json).
# full: largest threshold on the grid {0, .5, 1, 1.5, 2, 3, 4} with dev coverage >= 95%.
# rules_only: no positive threshold keeps coverage >= 95%, so abstain only without evidence.
ABSTAIN_THRESHOLD = {"full": 1.0, "rules_only": 0.0}
ABSTAIN_TEXT = "无法判断"


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def prior_correction(target_prior: float, source_prior: float = SOURCE_POSITIVE_RATE) -> float:
    """Analytic label-shift correction: logit(target_prior) - logit(source_prior)."""
    for name, value in (("target_prior", target_prior), ("source_prior", source_prior)):
        if not (0.0 < value < 1.0) or not math.isfinite(value):
            raise ValueError(f"{name} must be strictly between 0 and 1, got {value!r}")
    return logit(target_prior) - logit(source_prior)


@dataclass(frozen=True)
class RuleHit:
    """Single fired heuristic rule with its span, category tags, and score contribution."""

    term: str
    base_weight: float
    contribution: float
    tags: tuple[str, ...]


@dataclass(frozen=True)
class Prediction:
    """Explainable sentiment classification result."""

    label: int
    sentiment: str
    score: float
    # Uncalibrated legacy value sigmoid(|score| / 4) in [0.5, 1). NOT a probability.
    confidence_proxy: float
    hits: tuple[RuleHit, ...]
    clauses_count: int
    mode: str = "full"
    abstained: bool = False
    abstain_reason: str | None = None

    @property
    def confidence(self) -> float:
        """Deprecated alias of confidence_proxy (uncalibrated, not a probability)."""
        return self.confidence_proxy

    @property
    def prob_positive(self) -> float:
        """Legacy uncalibrated mapping sigmoid(score / 4). Not a calibrated probability."""
        return legacy_prob_positive(self.score)

    def to_dict(self, top_k: int | None = None) -> dict[str, object]:
        sorted_hits = sorted(self.hits, key=lambda h: abs(h.contribution), reverse=True)
        if top_k is not None:
            sorted_hits = sorted_hits[:top_k]
        return {
            "label": self.label,
            "sentiment": self.sentiment,
            "score": round(self.score, 4),
            "score_note": "score is a weighted rule sum (>=0 means positive); not a probability",
            "clauses_count": self.clauses_count,
            "mode": self.mode,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "hits": [
                {
                    "term": h.term,
                    "base_weight": round(h.base_weight, 4),
                    "contribution": round(h.contribution, 4),
                    "tags": list(h.tags),
                }
                for h in sorted_hits
            ],
        }


def preprocess(text: str) -> str:
    """Normalize Traditional Chinese characters and strip trailing merchant replies."""
    normalized = text.translate(_T2S_TRANS)
    return REPLY_RE.sub("", normalized).strip()


class SentimentClassifier:
    """Heuristic Learning Chinese review sentiment classifier."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        mode: str = "full",
        bias: float | None = None,
        target_prior: float | None = None,
    ) -> None:
        """Create a classifier.

        bias: initial score before any rule fires. Default: -1.50 in full mode (tuned on
            ChnSentiCorp dev) and 0.0 in rules_only mode.
        target_prior: optional positive rate of the domain the texts come from, in (0, 1).
            Adds the analytic prior correction
                delta = logit(target_prior) - logit(SOURCE_POSITIVE_RATE)
            to the score. Default None = no correction (zero-shot).
        The effective starting score is bias + delta.
        """
        if mode not in ("full", "rules_only"):
            raise ValueError(f"unknown mode: {mode!r} (expected 'full' or 'rules_only')")
        self.mode = mode
        if bias is None:
            bias = DECISION_BIAS if mode == "full" else 0.0
        if not math.isfinite(bias):
            raise ValueError(f"bias must be a finite number, got {bias!r}")
        self.bias = float(bias)
        self.target_prior = target_prior
        self.prior_shift = 0.0 if target_prior is None else prior_correction(target_prior)
        self.effective_bias = self.bias + self.prior_shift
        if weights is not None:
            self._weights = weights
        elif mode == "rules_only":
            self._weights = hand_weights()
        else:
            self._weights = get_ngram_weights()
        # rules_only scans longest terms first; sort once instead of on every call.
        self._terms_by_length = sorted(
            self._weights.items(), key=lambda kv: len(kv[0]), reverse=True
        )


    def _predict_rules_only(self, text: str) -> Prediction:
        """Round-3 hand-lexicon system: no count-mined table is consulted."""
        norm = preprocess(text)
        total = self.effective_bias
        hits: list[RuleHit] = []
        clauses = [x.strip() for x in CLAUSE_SPLIT_RE.split(norm) if x.strip()]
        terms = self._terms_by_length
        after_contrast = False
        for cl in clauses:
            mult = 1.0
            tags: list[str] = []
            if any(cl.startswith(h) or h in cl[:6] for h in CONTRAST_HEADS_R3):
                after_contrast = True
                mult = 1.5
                tags.append("转折加权")
            elif after_contrast:
                mult = 1.2
                tags.append("转折后句")
            if any(h in cl[:6] for h in CONCESSIVE_HEADS):
                mult = 0.6
                after_contrast = False
                tags = ["让步降权"]
            if any(h in cl[:8] for h in SUMMARY_HEADS):
                mult = 1.6
                tags.append("总结加权")

            used = [False] * len(cl)
            for term, base in terms:
                start = 0
                while True:
                    idx = cl.find(term, start)
                    if idx == -1:
                        break
                    end = idx + len(term)
                    if not any(used[idx:end]):
                        for k in range(idx, end):
                            used[k] = True
                        prefix = cl[max(0, idx - 6) : idx]
                        deg = 1.0
                        hit_tags = list(tags)
                        if any(d in prefix[-3:] for d in DEGREE_STRONG):
                            deg = 1.3
                            hit_tags.append("程度加强")
                        elif any(d in prefix[-3:] for d in DEGREE_MILD):
                            deg = 0.75
                            hit_tags.append("程度减弱")
                        val = base * deg
                        if not term.startswith(("不", "没", "无")):
                            if any(dn in prefix for dn in DOUBLE_NEG):
                                val = base * 1.15
                                hit_tags.append("双重否定")
                            elif any(
                                prefix.endswith(nw) or nw in prefix[-4:] for nw in NEG_WORDS_R3
                            ):
                                val = -base * 1.15
                                hit_tags.append("否定翻转")
                        total += val * mult
                        hits.append(
                            RuleHit(term, base, val * mult, tuple(hit_tags))
                        )
                    start = idx + 1
        if "？！" in text or "!?" in text or "???" in text or "？？？" in text:
            total -= 0.8
            hits.append(RuleHit("标点:？！/???", -0.8, -0.8, ("标点规则",)))
        label = 1 if total >= 0.0 else 0
        return Prediction(
            label=label,
            sentiment="正面" if label == 1 else "负面",
            score=total,
            confidence_proxy=1.0 / (1.0 + math.exp(-abs(total) / 4.0)),
            hits=tuple(hits),
            clauses_count=len(clauses),
            mode="rules_only",
        )

    def predict(self, text: str, abstain: bool = True) -> Prediction:
        """Predict sentiment. With abstain=True (default) return 无法判断 when there is
        no evidence (no rule fired) or |score| is below the dev-chosen threshold."""
        pred = self._predict_raw(text)
        if not abstain:
            return pred
        reason = None
        if not pred.hits:
            reason = "no_evidence"
        elif abs(pred.score) < ABSTAIN_THRESHOLD[self.mode]:
            reason = "low_margin"
        if reason is None:
            return pred
        return Prediction(
            label=-1,
            sentiment=ABSTAIN_TEXT,
            score=pred.score,
            confidence_proxy=pred.confidence_proxy,
            hits=pred.hits,
            clauses_count=pred.clauses_count,
            mode=pred.mode,
            abstained=True,
            abstain_reason=reason,
        )

    def predict_binary(self, text: str) -> Prediction:
        """Forced positive/negative prediction without abstention (used for benchmark accuracy)."""
        return self._predict_raw(text)

    def _predict_raw(self, text: str) -> Prediction:
        if self.mode == "rules_only":
            return self._predict_rules_only(text)
        norm = preprocess(text)
        clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(norm) if c.strip()]
        total = self.effective_bias
        seen_grams: set[str] = set()
        hits: list[RuleHit] = []
        after_contrast = False
        weights = self._weights

        for cl in clauses:
            mult = 1.0
            clause_tags: list[str] = []
            head6 = cl[:6]
            head8 = cl[:8]

            if any(h in head6 for h in CONTRAST_HEADS):
                after_contrast = True
                mult = CONTRAST_MULT
                clause_tags.append("转折加权")
            elif after_contrast:
                mult = AFTER_CONTRAST_MULT
                clause_tags.append("转折后句")

            if any(h in head6 for h in CONCESSIVE_HEADS):
                mult = CONCESSIVE_MULT
                after_contrast = False
                clause_tags = ["让步降权"]

            if any(h in head8 for h in SUMMARY_HEADS):
                mult = SUMMARY_MULT
                clause_tags.append("总结加权")

            length = len(cl)
            matched_spans: list[tuple[int, int, str, float]] = []
            for n in (4, 3, 2, 1):
                if length < n:
                    continue
                for i in range(length - n + 1):
                    g = cl[i : i + n]
                    w = weights.get(g)
                    if w is None or g in seen_grams:
                        continue
                    matched_spans.append((i, i + n, g, w))

            covered = [False] * length
            for i, j, g, w in matched_spans:
                if g in seen_grams:
                    continue
                seen_grams.add(g)
                is_sub = all(covered[k] for k in range(i, j))
                factor = (UNIGRAM_SUB_DECAY if len(g) == 1 else SUB_DECAY) if is_sub else 1.0
                for k in range(i, j):
                    covered[k] = True

                if factor == 0.0:
                    continue

                tags = list(clause_tags)
                if is_sub:
                    tags.append("子串衰减")

                eff_w = w * factor * mult
                if len(g) <= 2 and w > 0.45 and not g.startswith(("不", "没", "无")):
                    prefix = cl[max(0, i - 4) : i]
                    window = cl[max(0, i - 4) : min(length, j + 2)]
                    if (
                        prefix
                        and not any(ex in window for ex in NEG_EXEMPT)
                        and any(prefix.endswith(np) for np in NEG_PREFIX)
                    ):
                        eff_w = -eff_w * NEG_FLIP_SCALE
                        tags.append("否定翻转")

                total += eff_w
                hits.append(RuleHit(term=g, base_weight=w, contribution=eff_w, tags=tuple(tags)))

        if "？！" in norm or "!?" in norm or "???" in norm or "？？？" in norm:
            total -= 1.2
            hits.append(RuleHit(term="标点:？！/???", base_weight=-1.2, contribution=-1.2, tags=("标点规则",)))

        if norm.count("...") >= 2 or norm.count("。。。") >= 2:
            total -= 0.8
            hits.append(RuleHit(term="标点:连续省略号", base_weight=-0.8, contribution=-0.8, tags=("标点规则",)))

        label = 1 if total >= 0.0 else 0
        sentiment = "正面" if label == 1 else "负面"
        # Monotonic confidence proxy in [0.5, 1.0) via logistic squash of |score|
        confidence = 1.0 / (1.0 + math.exp(-abs(total) / 4.0))
        return Prediction(
            label=label,
            sentiment=sentiment,
            score=total,
            confidence_proxy=confidence,
            hits=tuple(hits),
            clauses_count=len(clauses),
        )


_DEFAULT_CLASSIFIERS: dict[str, SentimentClassifier] = {}


def classify(
    text: str,
    mode: str = "full",
    abstain: bool = True,
    bias: float | None = None,
    target_prior: float | None = None,
) -> Prediction:
    """Classify a Chinese review.

    mode="full": hand-written heuristic structure + count-mined n-gram log-odds table.
    mode="rules_only": hand-written heuristic structure + hand lexicon only.
    """
    if bias is None and target_prior is None:
        if mode not in _DEFAULT_CLASSIFIERS:
            _DEFAULT_CLASSIFIERS[mode] = SentimentClassifier(mode=mode)
        clf = _DEFAULT_CLASSIFIERS[mode]
    else:
        clf = SentimentClassifier(mode=mode, bias=bias, target_prior=target_prior)
    return clf.predict(text, abstain=abstain)
