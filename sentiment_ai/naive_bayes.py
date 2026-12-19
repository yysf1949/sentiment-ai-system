# -*- coding: utf-8 -*-
"""分类器模块：MultinomialNB（多项式朴素贝叶斯，纯 Python 自实现）

原理（对数空间计算，避免下溢）：
    先验概率      P(c) = (N_c + 1) / (N + |C|)                  （拉普拉斯平滑）
    条件概率      P(f | c) = (count(f, c) + α) / (Σ_f' count(f', c) + α·|V|)
    判别函数      log P(c | x) ∝ log P(c) + Σ_f count(f, x) · log P(f | c)
    预测          ŷ = argmax_c log P(c | x)
其中 α 为平滑系数（默认 1.0，即 Laplace 平滑），|V| 为词表大小。
"""
import math
from collections import Counter
from typing import Dict, List, Optional, Sequence


class MultinomialNB:
    """多项式朴素贝叶斯分类器，输入为“特征 -> 计数”的字典/Counter 列表。"""

    def __init__(self, alpha: float = 1.0):
        if alpha <= 0:
            raise ValueError("alpha 必须大于 0")
        self.alpha = float(alpha)
        self.classes_: List[str] = []
        self.class_doc_count_: Dict[str, int] = {}
        self.log_prior_: Dict[str, float] = {}
        self.log_likelihood_: Dict[str, Dict[str, float]] = {}
        self.vocab_: List[str] = []
        self.n_docs_: int = 0

    # ------------------------------------------------------------------ 训练
    def fit(self, X: Sequence[Dict[str, int]], y: Sequence[str]) -> "MultinomialNB":
        if len(X) != len(y):
            raise ValueError("特征数量与标签数量不一致：%d vs %d" % (len(X), len(y)))
        if not X:
            raise ValueError("训练数据为空")
        self.classes_ = sorted(set(y))
        self.n_docs_ = len(y)
        self.class_doc_count_ = dict(Counter(y))
        feature_tokens: Dict[str, Counter] = {c: Counter() for c in self.classes_}
        vocab = set()
        for x, label in zip(X, y):
            for feat, cnt in x.items():
                if cnt <= 0:
                    continue
                feature_tokens[label][feat] += cnt
                vocab.add(feat)
        self.vocab_ = sorted(vocab)
        n_classes = len(self.classes_)
        self.log_prior_ = {
            c: math.log((self.class_doc_count_[c] + 1.0) / (self.n_docs_ + n_classes))
            for c in self.classes_
        }
        v = len(self.vocab_)
        self.log_likelihood_ = {}
        for c in self.classes_:
            total = sum(feature_tokens[c].values())
            denom = total + self.alpha * max(v, 1)
            self.log_likelihood_[c] = {
                f: math.log((feature_tokens[c][f] + self.alpha) / denom) for f in self.vocab_
            }
        return self

    # ------------------------------------------------------------------ 推断
    def _joint_log_likelihood(self, x: Dict[str, int]) -> Dict[str, float]:
        scores = {}
        for c in self.classes_:
            ll = self.log_likelihood_[c]
            s = self.log_prior_[c]
            for feat, cnt in x.items():
                if cnt > 0 and feat in ll:
                    s += cnt * ll[feat]
            scores[c] = s
        return scores

    def predict_log_proba(self, X: Sequence[Dict[str, int]]) -> List[Dict[str, float]]:
        result = []
        for x in X:
            joint = self._joint_log_likelihood(x)
            m = max(joint.values())
            log_z = m + math.log(sum(math.exp(v - m) for v in joint.values()))
            result.append({c: joint[c] - log_z for c in self.classes_})
        return result

    def predict_proba(self, X: Sequence[Dict[str, int]]) -> List[Dict[str, float]]:
        probs = []
        for row in self.predict_log_proba(X):
            probs.append({c: math.exp(lp) for c, lp in row.items()})
        return probs

    def predict(self, X: Sequence[Dict[str, int]]) -> List[str]:
        preds = []
        for x in X:
            joint = self._joint_log_likelihood(x)
            # 并列时按类别名稳定排序，保证结果可复现
            preds.append(sorted(joint.items(), key=lambda kv: (-kv[1], kv[0]))[0][0])
        return preds

    # ------------------------------------------------------------------ 可解释性
    def most_informative_features(self, n: int = 10, positive_class: Optional[str] = None,
                                  negative_class: Optional[str] = None) -> List[tuple]:
        """返回最具类别区分度的特征：权重 = log P(f|正类) - log P(f|负类)。"""
        if len(self.classes_) < 2:
            return []
        pos = positive_class or self.classes_[0]
        neg = negative_class or self.classes_[-1]
        if pos == neg:
            return []
        weighted = []
        for f in self.vocab_:
            w = self.log_likelihood_[pos].get(f, 0.0) - self.log_likelihood_[neg].get(f, 0.0)
            weighted.append((f, round(w, 4)))
        weighted.sort(key=lambda t: (-abs(t[1]), t[0]))
        return weighted[:n]

    # ------------------------------------------------------------------ 持久化
    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "classes": list(self.classes_),
            "class_doc_count": dict(self.class_doc_count_),
            "log_prior": dict(self.log_prior_),
            "log_likelihood": {c: dict(ll) for c, ll in self.log_likelihood_.items()},
            "vocab": list(self.vocab_),
            "n_docs": self.n_docs_,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MultinomialNB":
        model = cls(alpha=float(data.get("alpha", 1.0)))
        model.classes_ = list(data.get("classes", []))
        model.class_doc_count_ = {k: int(v) for k, v in data.get("class_doc_count", {}).items()}
        model.log_prior_ = {k: float(v) for k, v in data.get("log_prior", {}).items()}
        model.log_likelihood_ = {
            c: {f: float(v) for f, v in ll.items()}
            for c, ll in data.get("log_likelihood", {}).items()
        }
        model.vocab_ = list(data.get("vocab", []))
        model.n_docs_ = int(data.get("n_docs", 0))
        return model

    def describe(self) -> dict:
        return {"alpha": self.alpha, "classes": list(self.classes_), "n_docs": self.n_docs_,
                "vocab_size": len(self.vocab_), "class_doc_count": dict(self.class_doc_count_)}
