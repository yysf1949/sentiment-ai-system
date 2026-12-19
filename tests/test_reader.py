# -*- coding: utf-8 -*-
"""tests/test_reader.py —— DataReader 数据读取与统计测试（13 个用例）。"""
import os
import shutil
import tempfile
import unittest

from sentiment_ai.reader import DataLoadError, DataReader, Sample

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


class TestDataReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sentiment_reader_")
        cls.reader = DataReader(cls.tmp)
        cls._write("sample.csv", "id,text,label\n1,手机很流畅,正面\n2,质量很差,负面\n3,非常满意,正面\n")
        cls._write("raw_no_id.csv", "text,label\n好用,正面\n难用,负面\n")
        cls._write("gbk.csv", "id,text,label\n1,物流很快,正面\n", encoding="gbk")
        cls._write("with_blank.csv", "id,text,label\n1,好用,正面\n,,\n2,,负面\n3,,正面\n4,一般,负面\n")
        cls._write("empty.csv", "")
        cls._write("bad_cols.csv", "id,content,label\n1,好用,正面\n")
        cls._write("texts.txt", "# 注释行\n非常好用\n\n  很失望  \n再次回购\n")
        cls._write("empty.txt", "\n\n# only comment\n")
        cls._write("words.txt", "# 词典\n手机\n耳机\n")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _write(cls, name, content, encoding="utf-8"):
        path = os.path.join(cls.tmp, name)
        with open(path, "w", encoding=encoding, newline="") as f:
            f.write(content)
        return path

    # ------------------------------------------------------------------ CSV
    def test_read_reviews_basic(self):
        samples = self.reader.read_reviews("sample.csv")
        self.assertEqual(len(samples), 3)
        self.assertEqual(samples[0], Sample(id="1", text="手机很流畅", label="正面"))
        self.assertEqual(samples[1].label, "负面")
        self.assertEqual(samples[2].text, "非常满意")

    def test_read_reviews_without_id_column_autofills(self):
        samples = self.reader.read_reviews("raw_no_id.csv")
        self.assertEqual([s.id for s in samples], ["1", "2"])

    def test_read_reviews_skips_blank_lines_and_empty_fields(self):
        samples = self.reader.read_reviews("with_blank.csv")
        self.assertEqual([s.id for s in samples], ["1", "4"])

    def test_read_reviews_gbk_encoding_fallback(self):
        samples = self.reader.read_reviews("gbk.csv")
        self.assertEqual(samples[0].text, "物流很快")

    def test_read_reviews_missing_file_raises(self):
        with self.assertRaises(DataLoadError):
            self.reader.read_reviews("not_exist.csv")

    def test_read_reviews_empty_file_raises(self):
        with self.assertRaises(DataLoadError):
            self.reader.read_reviews("empty.csv")

    def test_read_reviews_missing_columns_raises(self):
        with self.assertRaises(DataLoadError):
            self.reader.read_reviews("bad_cols.csv")

    # ------------------------------------------------------------------ TXT
    def test_read_texts_ignores_blank_and_comment_lines(self):
        texts = self.reader.read_texts("texts.txt")
        self.assertEqual(texts, ["非常好用", "很失望", "再次回购"])

    def test_read_texts_empty_raises(self):
        with self.assertRaises(DataLoadError):
            self.reader.read_texts("empty.txt")

    def test_read_words_strips_comments_and_blank(self):
        words = self.reader.read_words("words.txt")
        self.assertEqual(words, ["手机", "耳机"])

    def test_resolve_joins_data_dir_for_plain_name(self):
        self.assertTrue(self.reader.resolve("sample.csv").startswith(self.tmp))

    # ------------------------------------------------------------------ 统计
    def test_describe_counts_ratio_and_duplicates(self):
        samples = [Sample("1", "好用", "正面"), Sample("2", "好用", "正面"),
                   Sample("3", "好差", "负面"), Sample("4", "很差", "负面")]
        st = DataReader.describe(samples)
        self.assertEqual(st["total"], 4)
        self.assertEqual(st["labels"], {"正面": 2, "负面": 2})
        self.assertAlmostEqual(st["label_ratio"]["正面"], 0.5)
        self.assertEqual(st["duplicates"], 1)
        self.assertEqual(st["max_len"], 2)
        self.assertEqual(st["avg_len"], 2.0)

    def test_describe_texts_lengths(self):
        st = DataReader.describe_texts(["abc", "abcde"])
        self.assertEqual(st["total"], 2)
        self.assertEqual(st["max_len"], 5)
        self.assertEqual(st["min_len"], 3)
        self.assertEqual(st["avg_len"], 4.0)

    def test_bundled_dataset_is_valid(self):
        reader = DataReader(DATA_DIR)
        samples = reader.read_reviews()
        st = DataReader.describe(samples)
        self.assertEqual(st["total"], 1000)
        self.assertEqual(st["labels"], {"正面": 500, "负面": 500})
        self.assertEqual(st["duplicates"], 0)
        texts = reader.read_texts()
        self.assertEqual(len(texts), 24)


if __name__ == "__main__":
    unittest.main()
