# -*- coding: utf-8 -*-
"""核心分析模块：DataAnalyzer

职责（面向对象设计中的“控制层 / 服务层”）：
    * 组织“读取 → 分词 → 特征 → 训练 → 评估 → 预测”的完整流水线
    * 提供单条预测、批量预测、K 折交叉验证、消融实验等高层接口
    * 负责模型与配置的持久化（JSON），供图形界面与命令行复用
    * 输出预测的关键词贡献度（基于对数似然差的解释性输出）
"""
import json
import os
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

from . import evaluator as ev
from . import __version__
from .feature import FeatureExtractor
from .naive_bayes import MultinomialNB
from .reader import DataReader, Sample
from .tokenizer import Tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_nb.json")

POSITIVE_LABEL = "正面"
NEGATIVE_LABEL = "负面"

# 经 5 折交叉验证选定的默认模型配置（见消融实验）：否定修饰特征（不启用 Bigram 与卡方选择）
DEFAULT_CONFIG = {"alpha": 1.0, "use_negation": True, "use_bigram": False, "select_k": None, "min_freq": 1}
DEFAULT_SEED = 42          # 数据划分 / 交叉验证的默认随机种子
CHI2_TOP_K = 150           # 消融实验中卡方特征选择保留的特征数（可选降维开关）


@dataclass
class TrainingResult:
    """一次完整训练与留出评估的结果快照。"""

    config: dict = field(default_factory=dict)
    classes: List[str] = field(default_factory=list)
    label_counts: dict = field(default_factory=dict)
    train_size: int = 0
    test_size: int = 0
    vocab_size: int = 0
    feature_size: int = 0
    train_accuracy: float = 0.0
    test_metrics: dict = field(default_factory=dict)
    confusion: dict = field(default_factory=dict)
    top_features: List[tuple] = field(default_factory=list)
    chi2_top: List[tuple] = field(default_factory=list)
    train_seconds: float = 0.0
    eval_seconds: float = 0.0
    timestamp: str = ""
    data_summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingResult":
        names = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in data.items() if k in names}
        return cls(**clean)


@dataclass
class Prediction:
    """单条评论的预测结果。"""

    text: str
    label: str
    confidence: float
    proba: Dict[str, float]
    tokens: List[str]
    features: Dict[str, int]
    contributors: List[Tuple[str, float]] = field(default_factory=list)

    def to_row(self) -> dict:
        return {"text": self.text, "label": self.label, "confidence": self.confidence, "proba": self.proba}


class DataAnalyzer:
    """情感分析系统的核心分析器（训练 / 评估 / 预测 / 交叉验证 / 消融 / 持久化）。"""

    def __init__(self, alpha: float = 1.0, use_bigram: bool = False, use_negation: bool = False,
                 select_k: Optional[int] = None, min_freq: int = 1, data_dir: Optional[str] = None):
        self.alpha = float(alpha)
        self.use_bigram = bool(use_bigram)
        self.use_negation = bool(use_negation)
        self.select_k = int(select_k) if select_k else None
        self.min_freq = int(min_freq)
        self.data_dir = data_dir or DATA_DIR
        self.reader = DataReader(self.data_dir)
        self.tokenizer = Tokenizer(
            dict_path=os.path.join(self.data_dir, "dict.txt"),
            stopwords_path=os.path.join(self.data_dir, "stopwords.txt"),
        )
        self.extractor = FeatureExtractor(self.use_bigram, self.use_negation, self.min_freq)
        self.model = MultinomialNB(self.alpha)
        self.result: Optional[TrainingResult] = None
        self.trained = False

    @classmethod
    def create_default(cls, data_dir: Optional[str] = None) -> "DataAnalyzer":
        """构造系统默认配置的分析器（否定修饰特征）。"""
        return cls(data_dir=data_dir, **DEFAULT_CONFIG)

    # ------------------------------------------------------------------ 配置
    def config(self) -> dict:
        return {"alpha": self.alpha, "use_bigram": self.use_bigram, "use_negation": self.use_negation,
                "select_k": self.select_k, "min_freq": self.min_freq}

    def config_text(self) -> str:
        c = self.config()
        flags = []
        flags.append("否定修饰=%s" % ("开" if c["use_negation"] else "关"))
        flags.append("Bigram=%s" % ("开" if c["use_bigram"] else "关"))
        flags.append("卡方选择=%s" % (("Top-%d" % c["select_k"]) if c["select_k"] else "关"))
        flags.append("平滑系数α=%.1f" % c["alpha"])
        return "，".join(flags)

    # ------------------------------------------------------------------ 内部工具
    def load_samples(self, csv_file: str = "reviews.csv") -> List[Sample]:
        return self.reader.read_reviews(csv_file)

    def _tokens(self, samples: Sequence[Sample]) -> List[List[str]]:
        return [self.tokenizer.tokenize(s.text) for s in samples]

    def _build(self, train_samples: Sequence[Sample]) -> Tuple[FeatureExtractor, MultinomialNB]:
        """在给定训练集上拟合特征器（含卡方选择）与分类器，返回 (extractor, model)。"""
        train_tokens = self._tokens(train_samples)
        extractor = FeatureExtractor(self.use_bigram, self.use_negation, self.min_freq).fit(train_tokens)
        x_train = extractor.transform_many(train_tokens)
        y_train = [s.label for s in train_samples]
        if self.select_k:
            extractor.select_chi2([set(x) for x in x_train], y_train, self.select_k)
            x_train = [Counter({f: c for f, c in x.items() if f in extractor.selected_}) for x in x_train]
        model = MultinomialNB(self.alpha).fit(x_train, y_train)
        return extractor, model

    def _predict_samples(self, samples: Sequence[Sample], extractor: Optional[FeatureExtractor] = None,
                         model: Optional[MultinomialNB] = None) -> List[str]:
        ex = extractor or self.extractor
        md = model or self.model
        tokens = self._tokens(samples)
        return md.predict(ex.transform_many(tokens))

    # ------------------------------------------------------------------ 训练与评估
    def train(self, csv_file: str = "reviews.csv", test_ratio: float = 0.2, seed: int = DEFAULT_SEED,
              save_model_path: Optional[str] = None, verbose: bool = False) -> TrainingResult:
        """读取语料 → 分层划分 → 特征 → 训练 → 留出集评估，并保存结果快照。"""
        t0 = time.perf_counter()
        samples = self.load_samples(csv_file)
        summary = DataReader.describe(samples)
        labels = [s.label for s in samples]
        train_idx, test_idx = ev.stratified_split_indices(labels, test_ratio=test_ratio, seed=seed)
        train_samples = [samples[i] for i in train_idx]
        test_samples = [samples[i] for i in test_idx]
        self.extractor, self.model = self._build(train_samples)
        self.trained = True
        t1 = time.perf_counter()

        y_train_true = [s.label for s in train_samples]
        y_test_true = [s.label for s in test_samples]
        y_train_pred = self._predict_samples(train_samples)
        y_test_pred = self._predict_samples(test_samples)
        train_acc = ev.accuracy_score(y_train_true, y_train_pred)
        test_metrics = ev.classification_report(y_test_true, y_test_pred, labels=self.model.classes_)
        confusion = ev.confusion_matrix(y_test_true, y_test_pred, labels=self.model.classes_)
        top_features = self.model.most_informative_features(
            n=12, positive_class=POSITIVE_LABEL if POSITIVE_LABEL in self.model.classes_ else None,
            negative_class=NEGATIVE_LABEL if NEGATIVE_LABEL in self.model.classes_ else None)
        chi2_top = sorted(self.extractor.chi2_scores_.items(), key=lambda kv: (-kv[1], kv[0]))[:10] \
            if self.extractor.chi2_scores_ else []
        t2 = time.perf_counter()
        self.result = TrainingResult(
            config=self.config(), classes=list(self.model.classes_),
            label_counts=summary["labels"], train_size=len(train_samples), test_size=len(test_samples),
            vocab_size=len(self.extractor.vocab_), feature_size=self.extractor.feature_count(),
            train_accuracy=train_acc, test_metrics=test_metrics, confusion=confusion,
            top_features=top_features, chi2_top=chi2_top,
            train_seconds=round(t1 - t0, 4), eval_seconds=round(t2 - t1, 4),
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), data_summary=summary,
        )
        if save_model_path:
            self.save(save_model_path)
        if verbose:
            print("训练完成：训练集 %d 条，测试集 %d 条，词表 %d 维，入模特征 %d 维，测试集准确率 %.4f" % (
                len(train_samples), len(test_samples), len(self.extractor.vocab_),
                self.extractor.feature_count(), test_metrics["accuracy"]))
        return self.result

    # ------------------------------------------------------------------ 预测
    def predict(self, text: str) -> Prediction:
        """对单条文本进行情感预测，并给出概率分布与关键词贡献度。"""
        if not self.trained:
            raise RuntimeError("模型尚未训练或加载，请先调用 train() 或 load()")
        tokens = self.tokenizer.tokenize(text)
        feats = self.extractor.transform(tokens)
        proba = self.model.predict_proba([feats])[0]
        label = self.model.predict([feats])[0]
        return Prediction(text=text, label=label, confidence=round(proba[label], 4), proba=proba,
                          tokens=tokens, features=dict(feats), contributors=self._contributions(feats))

    def _contributions(self, feats: Dict[str, int], top_n: int = 6) -> List[Tuple[str, float]]:
        """计算各特征对“classes[0] vs classes[-1]”对数几率的贡献（正=支持 classes[0]）。"""
        classes = self.model.classes_
        if len(classes) < 2:
            return []
        first, last = classes[0], classes[-1]
        ll = self.model.log_likelihood_
        vals = []
        for feat, cnt in feats.items():
            if feat in ll[first] and feat in ll[last]:
                diff = cnt * (ll[first][feat] - ll[last][feat])
                vals.append((feat, round(diff, 4)))
        vals.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
        return vals[:top_n]

    def predict_batch(self, texts: Sequence[str]) -> List[Prediction]:
        return [self.predict(t) for t in texts]

    def predict_file(self, txt_file: str = "test_reviews.txt") -> List[Prediction]:
        return self.predict_batch(self.reader.read_texts(txt_file))

    # ------------------------------------------------------------------ 交叉验证与消融
    def cross_validate(self, csv_file: str = "reviews.csv", k: int = 5, seed: int = DEFAULT_SEED) -> dict:
        """分层 K 折交叉验证：每一折独立重建特征器与分类器，避免信息泄漏。"""
        samples = self.load_samples(csv_file)
        labels = [s.label for s in samples]
        splits = ev.stratified_kfold_indices(labels, k=k, seed=seed)
        folds = []
        for i, (train_idx, test_idx) in enumerate(splits, 1):
            tr = [samples[j] for j in train_idx]
            te = [samples[j] for j in test_idx]
            ex, model = self._build(tr)
            preds = self._predict_samples(te, ex, model)
            rep = ev.classification_report([s.label for s in te], preds, labels=model.classes_)
            folds.append({"fold": i, "train": len(tr), "test": len(te), "accuracy": rep["accuracy"],
                          "macro_f1": rep["macro"]["f1"]})
        accs = [f["accuracy"] for f in folds]
        f1s = [f["macro_f1"] for f in folds]
        return {"k": k, "folds": folds,
                "accuracy_mean": round(statistics.mean(accs), 4),
                "accuracy_std": round(statistics.stdev(accs) if k > 1 else 0.0, 4),
                "macro_f1_mean": round(statistics.mean(f1s), 4),
                "macro_f1_std": round(statistics.stdev(f1s) if k > 1 else 0.0, 4)}

    def ablation(self, csv_file: str = "reviews.csv", test_ratio: float = 0.2,
                 seed: int = DEFAULT_SEED) -> List[dict]:
        """消融实验：在相同数据划分下比较不同特征策略对测试集指标的影响。"""
        k = self.select_k or CHI2_TOP_K
        configs = [
            ("A 基线：Unigram 词袋", dict(use_negation=False, use_bigram=False, select_k=None)),
            ("B 基线 + Bigram 特征", dict(use_negation=False, use_bigram=True, select_k=None)),
            ("C 基线 + 否定修饰特征", dict(use_negation=True, use_bigram=False, select_k=None)),
            ("D 否定修饰 + Bigram", dict(use_negation=True, use_bigram=True, select_k=None)),
            ("E 否定修饰 + 卡方特征选择", dict(use_negation=True, use_bigram=False, select_k=k)),
        ]
        rows = []
        for name, cfg in configs:
            analyzer = DataAnalyzer(alpha=self.alpha, min_freq=self.min_freq, data_dir=self.data_dir, **cfg)
            res = analyzer.train(csv_file=csv_file, test_ratio=test_ratio, seed=seed)
            cv = analyzer.cross_validate(csv_file=csv_file, k=5, seed=seed)
            rows.append({"name": name, "accuracy": res.test_metrics["accuracy"],
                         "macro_f1": res.test_metrics["macro"]["f1"],
                         "cv_accuracy": cv["accuracy_mean"], "cv_std": cv["accuracy_std"],
                         "vocab_size": res.vocab_size, "feature_size": res.feature_size,
                         "train_seconds": res.train_seconds})
        return rows

    # ------------------------------------------------------------------ 持久化
    def save(self, path: str = MODEL_PATH) -> str:
        if not self.trained or self.result is None:
            raise RuntimeError("模型尚未训练，无法保存")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "version": __version__,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": self.config(),
            "extractor": self.extractor.to_dict(),
            "model": self.model.to_dict(),
            "result": self.result.to_dict(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        return path

    @classmethod
    def load(cls, path: str = MODEL_PATH, data_dir: Optional[str] = None) -> "DataAnalyzer":
        if not os.path.exists(path):
            raise FileNotFoundError("模型文件不存在：%s" % path)
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        cfg = payload.get("config", {})
        analyzer = cls(alpha=cfg.get("alpha", 1.0), use_bigram=cfg.get("use_bigram", False),
                       use_negation=cfg.get("use_negation", False), select_k=cfg.get("select_k"),
                       min_freq=cfg.get("min_freq", 1), data_dir=data_dir)
        analyzer.extractor = FeatureExtractor.from_dict(payload.get("extractor", {}))
        analyzer.model = MultinomialNB.from_dict(payload.get("model", {}))
        if payload.get("result"):
            analyzer.result = TrainingResult.from_dict(payload["result"])
        analyzer.trained = True
        return analyzer

    # ------------------------------------------------------------------ 展示辅助
    def model_card(self) -> dict:
        """返回界面/报告展示所需的模型概况。"""
        if not self.trained or self.result is None:
            return {"trained": False}
        r = self.result
        return {
            "trained": True,
            "config_text": self.config_text(),
            "timestamp": r.timestamp,
            "classes": list(self.model.classes_),
            "train_size": r.train_size,
            "test_size": r.test_size,
            "vocab_size": r.vocab_size,
            "feature_size": r.feature_size,
            "train_accuracy": r.train_accuracy,
            "test_accuracy": r.test_metrics.get("accuracy", 0.0),
            "macro_f1": r.test_metrics.get("macro", {}).get("f1", 0.0),
            "macro_precision": r.test_metrics.get("macro", {}).get("precision", 0.0),
            "macro_recall": r.test_metrics.get("macro", {}).get("recall", 0.0),
            "data_summary": r.data_summary,
            "top_features": r.top_features[:8],
        }
