# -*- coding: utf-8 -*-
"""特征工程模块：FeatureExtractor

支持的文本特征：
    * 一阶词袋（unigram）        —— 基线特征
    * Bigram 相邻词组合          —— 捕捉“不推荐 / 很满意 / 有点贵”等局部搭配
    * 否定修饰特征（NOT_词）      —— 否定词（可跨越程度副词）修饰其后的评价词时，
                                    用 NOT_词 替换原词特征，例如“不太好用”得到特征 {太, NOT_好用}
    * 卡方（Chi-Square）特征选择  —— 以特征出现与否同类别构建 2×2 列联表，
                                    保留卡方值最高的 K 个特征以降维、去噪
"""
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .tokenizer import DEGREE_WORDS, NEGATION_WORDS

NEG_PREFIX = "NOT_"


def chi_square_scores(doc_features: Sequence[Iterable[str]], labels: Sequence[str]) -> Dict[str, float]:
    """计算每个特征与类别标签的卡方统计量（多类别求和）。"""
    n = len(doc_features)
    if n == 0 or n != len(labels):
        return {}
    present: List[Set[str]] = [set(d.keys()) if isinstance(d, dict) else set(d) for d in doc_features]
    classes = sorted(set(labels))
    class_total = Counter(labels)
    all_feats: Set[str] = set()
    for s in present:
        all_feats.update(s)
    rows = list(zip(present, labels))
    scores: Dict[str, float] = {}
    for feat in all_feats:
        score = 0.0
        for c in classes:
            a = 0   # 包含特征且属于类别 c
            c_ = 0  # 包含特征且不属于类别 c
            for s, lab in rows:
                if feat in s:
                    if lab == c:
                        a += 1
                    else:
                        c_ += 1
            b = class_total[c] - a          # 不含特征且属于类别 c
            d = (n - class_total[c]) - c_   # 不含特征且不属于类别 c
            denom = (a + c_) * (b + d) * (a + b) * (c_ + d)
            if denom > 0:
                score += n * (a * d - b * c_) ** 2 / denom
        scores[feat] = round(score, 5)
    return scores


class FeatureExtractor:
    """文本 -> 特征计数向量 的转换器，同时负责词表构建与卡方特征选择。"""

    def __init__(self, use_bigram: bool = False, use_negation: bool = False, min_freq: int = 1):
        self.use_bigram = use_bigram
        self.use_negation = use_negation
        self.min_freq = min_freq
        self.vocab_: List[str] = []
        self.vocab_set_: Set[str] = set()
        self.selected_: Optional[Set[str]] = None
        self.chi2_scores_: Dict[str, float] = {}

    # ------------------------------------------------------------------ 特征构造
    def _raw_features(self, tokens: Sequence[str]) -> Counter:
        feats: Counter = Counter()
        pending_neg = False
        for tok in tokens:
            if tok in NEGATION_WORDS:
                pending_neg = True
                if not self.use_negation:
                    feats[tok] += 1      # 关闭否定处理时，否定词只作为普通词特征
                continue
            if tok in DEGREE_WORDS:
                feats[tok] += 1
                continue                 # 程度副词不打断否定作用域
            if self.use_negation and pending_neg:
                feats[NEG_PREFIX + tok] += 1   # 替换式：只保留否定复合特征
            else:
                feats[tok] += 1
            pending_neg = False
        if self.use_bigram:
            for i in range(len(tokens) - 1):
                feats[tokens[i] + "_" + tokens[i + 1]] += 1
        return feats

    # ------------------------------------------------------------------ 词表
    def fit(self, docs_tokens: Sequence[Sequence[str]]) -> "FeatureExtractor":
        """根据训练集文档构建词表（仅保留文档频次 >= min_freq 的特征）。"""
        df: Counter = Counter()
        for tokens in docs_tokens:
            for feat in self._raw_features(tokens).keys():
                df[feat] += 1
        self.vocab_ = sorted(f for f, c in df.items() if c >= self.min_freq)
        self.vocab_set_ = set(self.vocab_)
        self.selected_ = None
        self.chi2_scores_ = {}
        return self

    def transform(self, tokens: Sequence[str]) -> Counter:
        """把一条评论的 token 序列转换为特征计数向量（未见过或未入选的特征被忽略）。"""
        raw = self._raw_features(tokens)
        if self.vocab_set_:
            out = Counter({f: c for f, c in raw.items() if f in self.vocab_set_})
        else:
            out = raw
        if self.selected_ is not None:
            out = Counter({f: c for f, c in out.items() if f in self.selected_})
        return out

    def transform_many(self, docs_tokens: Sequence[Sequence[str]]) -> List[Counter]:
        return [self.transform(t) for t in docs_tokens]

    # ------------------------------------------------------------------ 卡方选择
    def select_chi2(self, doc_features: Sequence[Iterable[str]], labels: Sequence[str],
                    k: Optional[int] = None) -> List[Tuple[str, float]]:
        """按卡方值从高到低保留前 k 个特征；k 为 None/<=0/超过候选数时保留全部。

        返回按卡方值降序排列的 (特征, 卡方值) 列表。
        """
        candidates: Set[str] = set()
        for d in doc_features:
            candidates.update(d.keys() if isinstance(d, dict) else d)
        if self.vocab_set_:
            candidates &= self.vocab_set_
        scores = chi_square_scores(doc_features, labels)
        self.chi2_scores_ = {f: scores.get(f, 0.0) for f in candidates}
        ranked = sorted(candidates, key=lambda f: (-self.chi2_scores_[f], f))
        if k is not None and 0 < k < len(ranked):
            chosen = ranked[:k]
        else:
            chosen = ranked
        self.selected_ = set(chosen)
        return [(f, self.chi2_scores_[f]) for f in chosen]

    # ------------------------------------------------------------------ 持久化
    def to_dict(self) -> dict:
        return {
            "use_bigram": self.use_bigram,
            "use_negation": self.use_negation,
            "min_freq": self.min_freq,
            "vocab": list(self.vocab_),
            "selected": sorted(self.selected_) if self.selected_ is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureExtractor":
        ex = cls(use_bigram=bool(data.get("use_bigram", False)),
                 use_negation=bool(data.get("use_negation", False)),
                 min_freq=int(data.get("min_freq", 1)))
        ex.vocab_ = list(data.get("vocab", []))
        ex.vocab_set_ = set(ex.vocab_)
        sel = data.get("selected")
        ex.selected_ = set(sel) if sel is not None else None
        return ex

    def feature_count(self) -> int:
        """当前实际参与建模的特征数。"""
        if self.selected_ is not None:
            return len(self.selected_)
        return len(self.vocab_)

    def describe(self) -> dict:
        return {"use_bigram": self.use_bigram, "use_negation": self.use_negation,
                "min_freq": self.min_freq, "vocab_size": len(self.vocab_),
                "selected_size": len(self.selected_) if self.selected_ is not None else None}
