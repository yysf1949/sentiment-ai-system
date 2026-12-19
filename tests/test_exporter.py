# -*- coding: utf-8 -*-
"""tests/test_exporter.py —— ResultExporter 导出功能测试（11 个用例）。"""
import csv
import os
import shutil
import tempfile
import unittest

from PIL import Image

from sentiment_ai.analyzer import DataAnalyzer
from sentiment_ai.exporter import ResultExporter


class TestExporter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sentiment_export_")
        cls.analyzer = DataAnalyzer.create_default()
        cls.result = cls.analyzer.train()
        cls.preds = cls.analyzer.predict_batch(["非常好用，推荐购买！", "质量很差，非常失望。", "整体不错，就是续航稍微有点短。"])
        cls.exporter = ResultExporter(cls.tmp)
        cls.cv = {"k": 2, "folds": [
            {"fold": 1, "train": 500, "test": 500, "accuracy": 0.95, "macro_f1": 0.95},
            {"fold": 2, "train": 500, "test": 500, "accuracy": 0.96, "macro_f1": 0.96}],
            "accuracy_mean": 0.955, "accuracy_std": 0.007, "macro_f1_mean": 0.955, "macro_f1_std": 0.007}
        cls.ablation = [{"name": "A 基线：Unigram 词袋", "accuracy": 0.93, "macro_f1": 0.93,
                         "vocab_size": 175, "feature_size": 175, "train_seconds": 0.04},
                        {"name": "E 否定修饰 + 卡方特征选择", "accuracy": 0.96, "macro_f1": 0.96,
                         "vocab_size": 182, "feature_size": 150, "train_seconds": 0.2}]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_path_joins_out_dir(self):
        self.assertEqual(self.exporter.path("a.csv"), os.path.join(self.tmp, "a.csv"))

    def test_predictions_csv_header_and_rows(self):
        path = self.exporter.save_predictions_csv(self.preds)
        with open(path, "rb") as f:
            self.assertTrue(f.read(3) == b"\xef\xbb\xbf", "应使用 utf-8-sig 以便 Excel 正确识别中文")
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["序号", "评论文本", "预测标签", "置信度", "正面概率", "负面概率", "关键词贡献TOP3"])
        self.assertEqual(len(rows), 1 + len(self.preds))
        self.assertEqual(rows[1][1], "非常好用，推荐购买！")
        self.assertEqual(rows[1][2], "正面")

    def test_predictions_csv_with_empty_list(self):
        path = self.exporter.save_predictions_csv([], "empty.csv")
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows), 1)

    def test_metrics_png_is_valid(self):
        path = self.exporter.save_metrics_png(self.result)
        with Image.open(path) as img:
            self.assertEqual(img.format, "PNG")
            self.assertEqual(img.size, (920, 460))

    def test_confusion_png_is_valid(self):
        path = self.exporter.save_confusion_png(self.result.confusion)
        with Image.open(path) as img:
            self.assertEqual(img.format, "PNG")
            self.assertGreater(img.size[0], 400)

    def test_ablation_png_is_valid(self):
        path = self.exporter.save_ablation_png(self.ablation)
        with Image.open(path) as img:
            self.assertEqual(img.format, "PNG")
            self.assertEqual(img.size[1], 128 + 92 * 2 + 46)

    def test_report_html_contains_required_sections(self):
        path = self.exporter.save_report_html(self.result)
        content = open(path, "r", encoding="utf-8").read()
        for key in ["SentimentAI 评估报告", "测试集准确率", "分类指标", "混淆矩阵", "最具区分度的特征",
                    "多项式朴素贝叶斯", "卡方选择 = 关"]:
            self.assertIn(key, content)
        self.assertIn("%.2f%%" % (self.result.test_metrics["accuracy"] * 100), content)

    def test_report_html_with_cv_and_ablation(self):
        path = self.exporter.save_report_html(self.result, "full.html", cv=self.cv, ablation=self.ablation)
        content = open(path, "r", encoding="utf-8").read()
        self.assertIn("2 折交叉验证", content)
        self.assertIn("消融实验", content)
        self.assertIn("E 否定修饰 + 卡方特征选择", content)

    def test_text_report_contains_summary(self):
        path = self.exporter.save_text_report(self.result, cv=self.cv, ablation=self.ablation)
        content = open(path, "r", encoding="utf-8").read()
        for key in ["SentimentAI 评估摘要", "准确率(Accuracy)", "混淆矩阵", "折交叉验证", "消融实验"]:
            self.assertIn(key, content)

    def test_export_all_creates_all_files(self):
        files = self.exporter.export_all(self.result, self.preds, cv=self.cv, ablation=self.ablation)
        self.assertEqual(len(files), 6)
        for p in files:
            self.assertTrue(os.path.exists(p), p)
        names = {os.path.basename(p) for p in files}
        self.assertEqual(names, {"predictions.csv", "evaluation_report.html", "evaluation_summary.txt",
                                 "metrics.png", "confusion.png", "ablation.png"})

    def test_list_exports_returns_file_metadata(self):
        items = self.exporter.list_exports()
        self.assertTrue(items)
        for it in items:
            self.assertIn("name", it)
            self.assertIn("size", it)
            self.assertTrue(os.path.exists(it["path"]))


if __name__ == "__main__":
    unittest.main()
