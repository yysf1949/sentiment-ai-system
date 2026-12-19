# -*- coding: utf-8 -*-
"""tests/test_tokenizer.py —— 正向最大匹配分词与停用词过滤测试（13 个用例）。"""
import os
import unittest

from sentiment_ai.tokenizer import DEGREE_WORDS, NEGATION_WORDS, Tokenizer

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


class TestSegment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = Tokenizer(dictionary=["手机", "很", "流畅", "好用", "不", "太", "不太", "满意", "推荐",
                                       "性价比", "高", "非常", "的", "了", "屏幕", "清晰"],
                           stopwords=["的", "了"])

    def test_segment_basic_fmm(self):
        self.assertEqual(self.tk.segment("手机很流畅"), ["手机", "很", "流畅"])

    def test_segment_longest_match_preferred(self):
        # 优先匹配最长的“性价比”，而不是切成“性/价/比”
        self.assertEqual(self.tk.segment("性价比高"), ["性价比", "高"])

    def test_segment_unknown_chars_fallback_single(self):
        self.assertEqual(self.tk.segment("蓝牙"), ["蓝", "牙"])

    def test_segment_skips_punctuation_and_spaces(self):
        self.assertEqual(self.tk.segment("手机，很流畅！ 屏幕 清晰。"),
                         ["手机", "很", "流畅", "屏幕", "清晰"])

    def test_segment_groups_ascii_words(self):
        self.assertEqual(self.tk.segment("Python3.14 好用"), ["python3.14", "好用"])

    def test_segment_empty_text(self):
        self.assertEqual(self.tk.segment(""), [])
        self.assertEqual(self.tk.segment("   "), [])

    def test_segment_negation_words_joined_in_dictionary(self):
        # “不太好用”= 不太 / 好用（最长匹配优先于“不”）
        self.assertEqual(self.tk.segment("不太好用"), ["不太", "好用"])


class TestTokenize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = Tokenizer(dictionary=["手机", "很", "流畅", "好用", "不", "太", "不太", "满意", "推荐", "的", "了",
                                       "屏幕", "性价比"],
                           stopwords=["的", "了"])

    def test_tokenize_filters_stopwords(self):
        self.assertEqual(self.tk.tokenize("手机的屏幕"), ["手机", "屏幕"])

    def test_tokenize_keeps_negation_and_degree_words(self):
        tokens = self.tk.tokenize("不太好用")
        self.assertEqual(tokens, ["不太", "好用"])
        self.assertIn("不太", NEGATION_WORDS)

    def test_tokenize_drops_english_stopwords(self):
        self.assertEqual(self.tk.tokenize("the 手机 is good"), ["手机", "good"])

    def test_lexicon_constants(self):
        for w in ["不", "不太", "并不", "不怎么", "毫不", "没有", "一点也不"]:
            self.assertIn(w, NEGATION_WORDS)
        for w in ["很", "非常", "太", "特别", "有点", "稍微", "比较"]:
            self.assertIn(w, DEGREE_WORDS)

    def test_max_word_len_default_and_custom(self):
        self.assertEqual(self.tk.max_word_len, 3)
        custom = Tokenizer(dictionary=["手机", "很", "流畅"], stopwords=[], max_word_len=1)
        self.assertEqual(custom.segment("手机很流畅"), ["手", "机", "很", "流", "畅"])

    def test_describe_returns_sizes(self):
        info = self.tk.describe()
        self.assertEqual(info["dict_size"], 13)
        self.assertEqual(info["stopwords_size"], 2)
        self.assertEqual(info["max_word_len"], 3)

    def test_bundled_dict_and_stopwords_tokenize_naturally(self):
        tk = Tokenizer(dict_path=os.path.join(DATA_DIR, "dict.txt"),
                       stopwords_path=os.path.join(DATA_DIR, "stopwords.txt"))
        tokens = tk.tokenize("非常好用，已经推荐给朋友了！")
        self.assertEqual(tokens, ["非常", "好用", "推荐", "朋友"])
        info = tk.describe()
        self.assertGreater(info["dict_size"], 200)
        self.assertGreater(info["stopwords_size"], 50)


if __name__ == "__main__":
    unittest.main()
