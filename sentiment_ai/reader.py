# -*- coding: utf-8 -*-
"""数据输入模块：DataReader

职责：
    * 读取带标注的评论语料 CSV（列：id, text, label）
    * 读取待预测的纯文本文件 TXT（每行一条评论，忽略空行与 # 注释行）
    * 对数据进行校验与统计描述（类别分布、平均长度、重复文本等）

编码策略：优先 utf-8-sig，失败时自动回退 gbk / utf-8。
"""
import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional


class DataLoadError(Exception):
    """数据文件缺失、格式错误或内容为空时抛出。"""


@dataclass
class Sample:
    """一条带标注的评论样本。"""

    id: str
    text: str
    label: str


class DataReader:
    """数据读取器：负责把磁盘上的原始数据转换为内存对象。"""

    ENCODINGS = ("utf-8-sig", "utf-8", "gbk")

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

    # ------------------------------------------------------------------ 基础工具
    def resolve(self, filename: str) -> str:
        """若传入相对文件名则拼接到 data_dir 下，否则原样返回。"""
        if os.path.isabs(filename) or os.path.dirname(filename):
            return filename
        return os.path.join(self.data_dir, filename)

    def _read_text(self, path: str) -> str:
        if not os.path.exists(path):
            raise DataLoadError("文件不存在：%s" % path)
        last_error = None
        for enc in self.ENCODINGS:
            try:
                with open(path, "r", encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError as e:  # 换下一种编码重试
                last_error = e
        raise DataLoadError("无法识别文件编码：%s（%s）" % (path, last_error))

    # ------------------------------------------------------------------ 读取接口
    def read_reviews(self, filename: str = "reviews.csv",
                     text_col: str = "text", label_col: str = "label",
                     id_col: str = "id") -> List[Sample]:
        """读取标注语料 CSV，返回 Sample 列表。

        规则：自动跳过空行；text 为空的行丢弃；label 为空的行丢弃；
        缺失 id 列时自动用行号补齐。
        """
        path = self.resolve(filename)
        if not os.path.exists(path):
            raise DataLoadError("语料文件不存在：%s" % path)
        content = self._read_text(path)
        if not content.strip():
            raise DataLoadError("语料文件为空：%s" % path)
        reader = csv.DictReader(content.splitlines())
        if not reader.fieldnames:
            raise DataLoadError("CSV 缺少表头：%s" % path)
        fields = [f.strip() for f in reader.fieldnames]
        if text_col not in fields or label_col not in fields:
            raise DataLoadError("CSV 缺少必需列：需要 %s 与 %s，实际为 %s" % (text_col, label_col, fields))
        has_id = id_col in fields
        samples: List[Sample] = []
        for row in reader:
            # 兼容表头带空格的情况
            row = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
            text = row.get(text_col, "")
            label = row.get(label_col, "")
            if not text or not label:
                continue
            sid = row.get(id_col, "") if has_id else ""
            if not sid:
                sid = str(len(samples) + 1)
            samples.append(Sample(id=sid, text=text, label=label))
        if not samples:
            raise DataLoadError("语料文件中没有有效样本：%s" % path)
        return samples

    def read_texts(self, filename: str = "test_reviews.txt") -> List[str]:
        """读取待预测文本 TXT，每行一条，忽略空行与 # 开头的注释行。"""
        path = self.resolve(filename)
        content = self._read_text(path)
        texts = []
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            texts.append(line)
        if not texts:
            raise DataLoadError("待预测文本为空：%s" % path)
        return texts

    def read_words(self, filename: str) -> List[str]:
        """读取词表类文件（每行一个词），用于词典 / 停用词表。"""
        path = self.resolve(filename)
        content = self._read_text(path)
        return [w.strip() for w in content.splitlines() if w.strip() and not w.strip().startswith("#")]

    # ------------------------------------------------------------------ 统计描述
    @staticmethod
    def describe(samples: List[Sample]) -> Dict:
        """统计语料规模、类别分布与文本长度分布。"""
        if not samples:
            return {"total": 0, "labels": {}, "label_ratio": {}, "avg_len": 0.0,
                    "max_len": 0, "min_len": 0, "duplicates": 0}
        labels: Dict[str, int] = {}
        lengths = []
        seen = set()
        duplicates = 0
        for s in samples:
            labels[s.label] = labels.get(s.label, 0) + 1
            lengths.append(len(s.text))
            if s.text in seen:
                duplicates += 1
            seen.add(s.text)
        total = len(samples)
        return {
            "total": total,
            "labels": labels,
            "label_ratio": {k: round(v / total, 4) for k, v in labels.items()},
            "avg_len": round(sum(lengths) / total, 2),
            "max_len": max(lengths),
            "min_len": min(lengths),
            "duplicates": duplicates,
        }

    @staticmethod
    def describe_texts(texts: List[str]) -> Dict:
        """统计待预测文本集合的规模与长度。"""
        if not texts:
            return {"total": 0, "avg_len": 0.0, "max_len": 0, "min_len": 0}
        lengths = [len(t) for t in texts]
        return {
            "total": len(texts),
            "avg_len": round(sum(lengths) / len(lengths), 2),
            "max_len": max(lengths),
            "min_len": min(lengths),
        }
