# -*- coding: utf-8 -*-
"""中文分词模块：Tokenizer

算法：正向最大匹配（FMM，Forward Maximum Matching）
    1. 从左到右扫描文本，遇到英文/数字串整体作为一个词；
    2. 遇到汉字串时，从当前位置起取长度不超过 max_word_len 的最长子串，
       若在词典中则切分输出；否则长度减 1 继续尝试；长度减到 1 仍不匹配则单字成词；
    3. 标点与空白直接跳过。

词性辅助集合：
    * NEGATION_WORDS  否定词（不、不太、并不、不怎么、毫不、没有 …）
    * DEGREE_WORDS    程度副词（很、非常、太、有点 …）
    停用词表从 data/stopwords.txt 读取，但否定词与程度副词不会被过滤，
    因为它们需要传递给特征工程模块用于“否定修饰特征”的构造。
"""
from typing import Iterable, List, Optional, Set

PUNCTUATIONS = set("，。！？、；：\"“”‘’（）【】《》〈〉…—－-,.!?;:()[]{}<>|/\\~`@#$%^&*=+· 　\t\r\n")

NEGATION_WORDS = frozenset(["不", "不太", "并不", "并不太", "不怎么", "毫不", "没有", "没", "未", "别", "莫", "非", "无",
                            "完全不", "一点也不", "一点都不", "根本", "毫无"])
DEGREE_WORDS = frozenset(["很", "非常", "太", "特别", "十分", "有点", "稍微", "比较", "相当", "极其",
                          "略微", "超级", "挺", "蛮", "格外", "完全", "一点", "一点点", "真的", "确实", "完全不"])

ENGLISH_STOPWORDS = frozenset(["a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and", "or",
                               "in", "on", "at", "for", "it", "this", "that"])


class Tokenizer:
    """基于词典的正向最大匹配分词器。"""

    def __init__(self, dict_path: Optional[str] = None, stopwords_path: Optional[str] = None,
                 dictionary: Optional[Iterable[str]] = None, stopwords: Optional[Iterable[str]] = None,
                 max_word_len: Optional[int] = None):
        words: Set[str] = set()
        if dictionary is not None:
            words.update(w.strip().lower() for w in dictionary if w and w.strip())
        elif dict_path is not None:
            with open(dict_path, "r", encoding="utf-8") as f:
                for line in f:
                    w = line.strip()
                    if w and not w.startswith("#"):
                        words.add(w.lower())
        self.dictionary: Set[str] = words
        self.stopwords: Set[str] = set()
        if stopwords is not None:
            self.stopwords.update(w.strip().lower() for w in stopwords if w and w.strip())
        elif stopwords_path is not None:
            with open(stopwords_path, "r", encoding="utf-8") as f:
                for line in f:
                    w = line.strip()
                    if w and not w.startswith("#"):
                        self.stopwords.add(w.lower())
        if max_word_len is not None:
            self.max_word_len = max_word_len
        else:
            self.max_word_len = max((len(w) for w in self.dictionary), default=1)

    # ------------------------------------------------------------------ 分词
    def segment(self, text: str) -> List[str]:
        """正向最大匹配：返回原始切分结果（保留否定词、程度副词与停用词）。"""
        if not text:
            return []
        text = text.strip()
        tokens: List[str] = []
        i, n = 0, len(text)
        max_len = self.max_word_len
        while i < n:
            ch = text[i]
            if ch in PUNCTUATIONS or ch.isspace():
                i += 1
                continue
            # 英文/数字串整体切分
            if self._is_ascii_word_char(ch):
                j = i
                while j < n and self._is_ascii_word_char(text[j]):
                    j += 1
                tokens.append(text[i:j].lower())
                i = j
                continue
            # 正向最大匹配
            end = min(n, i + max_len)
            matched = None
            for k in range(end, i, -1):
                piece = text[i:k]
                if piece in self.dictionary:
                    matched = piece
                    break
            if matched is None:
                matched = ch
            tokens.append(matched)
            i += len(matched)
        return tokens

    def tokenize(self, text: str) -> List[str]:
        """分词 + 停用词过滤；否定词与程度副词始终保留，供特征工程使用。"""
        result = []
        for tok in self.segment(text):
            if tok in NEGATION_WORDS or tok in DEGREE_WORDS:
                result.append(tok)
            elif tok in self.stopwords or tok in ENGLISH_STOPWORDS:
                continue
            elif all(c in PUNCTUATIONS for c in tok):
                continue
            else:
                result.append(tok)
        return result

    @staticmethod
    def _is_ascii_word_char(ch: str) -> bool:
        return ch.isascii() and (ch.isalnum() or ch in "_-+#.@'")

    def describe(self) -> dict:
        """词典与停用词表规模，便于界面/报告展示。"""
        return {"dict_size": len(self.dictionary), "stopwords_size": len(self.stopwords),
                "max_word_len": self.max_word_len}
