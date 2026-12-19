# -*- coding: utf-8 -*-
"""tests/test_analyzer.py —— DataAnalyzer 训练 / 预测 / 交叉验证 / 消融 / 持久化测试（19 个用例）。"""
import os
import shutil
import tempfile
import unittest

from sentiment_ai.analyzer import DEFAULT_CONFIG, MODEL_PATH, DataAnalyzer


class TestAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sentiment_analyzer_")
        cls.analyzer = DataAnalyzer.create_default()
        cls.result = cls.analyzer.train()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ------------------------------------------------------------------ 训练
    def test_default_config(self):
        self.assertEqual(self.analyzer.config(), DEFAULT_CONFIG)
        self.assertTrue(self.analyzer.trained)
        text = self.analyzer.config_text()
        self.assertIn("否定修饰=开", text)
        self.assertIn("Bigram=关", text)
        self.assertIn("卡方选择=关", text)

    def test_train_result_structure(self):
        r = self.result
        self.assertEqual(r.train_size, 800)
        self.assertEqual(r.test_size, 200)
        self.assertEqual(r.train_size + r.test_size, 1000)
        self.assertEqual(r.classes, ["正面", "负面"])
        self.assertEqual(r.label_counts, {"正面": 500, "负面": 500})
        self.assertEqual(sum(sum(row) for row in r.confusion["matrix"]), 200)
        self.assertEqual(r.feature_size, r.vocab_size)
        self.assertGreater(r.feature_size, 100)
        self.assertEqual(len(r.top_features), 12)
        self.assertEqual(r.chi2_top, [])
        self.assertGreater(r.train_seconds, 0)
        self.assertGreater(r.eval_seconds, 0)
        self.assertTrue(r.timestamp)

    def test_holdout_metrics_are_reasonable(self):
        r = self.result
        self.assertGreaterEqual(r.test_metrics["accuracy"], 0.90)
        self.assertGreaterEqual(r.test_metrics["macro"]["f1"], 0.90)
        self.assertEqual(set(r.test_metrics["per_class"].keys()), {"正面", "负面"})
        self.assertGreaterEqual(r.train_accuracy, r.test_metrics["accuracy"] - 0.05)

    def test_training_is_deterministic(self):
        again = DataAnalyzer.create_default().train()
        self.assertEqual(again.test_metrics["accuracy"], self.result.test_metrics["accuracy"])
        self.assertEqual(again.confusion["matrix"], self.result.confusion["matrix"])

    def test_top_features_have_signed_weights(self):
        weights = dict(self.result.top_features)
        self.assertTrue(any(w > 0 for w in weights.values()))
        self.assertTrue(any(w < 0 for w in weights.values()))

    def test_chi2_selection_reduces_features_when_enabled(self):
        analyzer = DataAnalyzer(use_negation=True, select_k=150)
        res = analyzer.train()
        self.assertEqual(res.feature_size, 150)
        self.assertLess(res.feature_size, res.vocab_size)
        self.assertEqual(len(res.chi2_top), 10)
        scores = [s for _, s in res.chi2_top]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(any(f.startswith("NOT_") for f, _ in res.chi2_top))
        self.assertTrue(analyzer.config_text().endswith("卡方选择=Top-150，平滑系数α=1.0"))

    # ------------------------------------------------------------------ 预测
    def test_predict_returns_prediction_fields(self):
        p = self.analyzer.predict("非常好用，已经推荐给朋友了！")
        self.assertEqual(p.label, "正面")
        self.assertAlmostEqual(sum(p.proba.values()), 1.0, places=6)
        self.assertAlmostEqual(p.confidence, round(p.proba[p.label], 4), places=6)
        self.assertIn("好用", p.tokens)
        self.assertIn("好用", p.features)

    def test_predict_obvious_positive_and_negative(self):
        self.assertEqual(self.analyzer.predict("非常满意！").label, "正面")
        self.assertEqual(self.analyzer.predict("手机很流畅，屏幕很清晰。").label, "正面")
        self.assertEqual(self.analyzer.predict("质量很差，太失望了！").label, "负面")
        self.assertEqual(self.analyzer.predict("客服很敷衍，问题一直没解决。").label, "负面")

    def test_predict_negation_is_handled(self):
        neg = self.analyzer.predict("这个手机不太好用。")
        self.assertEqual(neg.label, "负面")
        self.assertIn("NOT_好用", neg.features)
        self.assertNotIn("好用", neg.features)

    def test_contributors_sorted_by_absolute_value(self):
        p = self.analyzer.predict("非常好用，已经推荐给朋友了！")
        self.assertLessEqual(len(p.contributors), 6)
        abs_vals = [abs(w) for _, w in p.contributors]
        self.assertEqual(abs_vals, sorted(abs_vals, reverse=True))
        weights = dict(p.contributors)
        self.assertGreater(weights.get("好用", 0), 0)

    def test_predict_batch_and_file(self):
        preds = self.analyzer.predict_file()
        self.assertEqual(len(preds), 24)
        for p in preds:
            self.assertIn(p.label, ["正面", "负面"])
            self.assertAlmostEqual(sum(p.proba.values()), 1.0, places=6)
        self.assertEqual([p.text for p in preds], self.analyzer.reader.read_texts())

    def test_predict_untrained_raises(self):
        with self.assertRaises(RuntimeError):
            DataAnalyzer.create_default().predict("随便说点什么")

    def test_model_card(self):
        card = self.analyzer.model_card()
        self.assertTrue(card["trained"])
        self.assertEqual(card["classes"], ["正面", "负面"])
        self.assertEqual(card["feature_size"], card["vocab_size"])
        self.assertIn("test_accuracy", card)

    # ------------------------------------------------------------------ 交叉验证与消融
    def test_cross_validate_structure(self):
        cv = self.analyzer.cross_validate(k=5)
        self.assertEqual(cv["k"], 5)
        self.assertEqual(len(cv["folds"]), 5)
        for f in cv["folds"]:
            self.assertEqual(f["test"], 200)
            self.assertEqual(f["train"], 800)
        self.assertGreaterEqual(cv["accuracy_mean"], 0.85)
        self.assertGreaterEqual(cv["accuracy_std"], 0.0)
        self.assertGreaterEqual(cv["macro_f1_mean"], 0.85)

    def test_ablation_rows_and_dimension_reduction(self):
        rows = self.analyzer.ablation()
        self.assertEqual(len(rows), 5)
        self.assertTrue(rows[0]["name"].startswith("A"))
        self.assertTrue(rows[-1]["name"].startswith("E"))
        for r in rows:
            self.assertGreaterEqual(r["accuracy"], 0.8)
            self.assertGreater(r["vocab_size"], 0)
            self.assertGreater(r["feature_size"], 0)
            self.assertIn("cv_accuracy", r)
            self.assertGreaterEqual(r["cv_accuracy"], 0.8)
        # 完整模型（卡方 Top-150）的入模特征数少于 Bigram 配置的词表维度
        self.assertEqual(rows[-1]["feature_size"], 150)
        self.assertGreater(rows[3]["vocab_size"], rows[-1]["feature_size"])

    # ------------------------------------------------------------------ 持久化
    def test_save_and_load_roundtrip(self):
        path = os.path.join(self.tmp, "model.json")
        self.analyzer.save(path)
        self.assertTrue(os.path.exists(path))
        loaded = DataAnalyzer.load(path)
        self.assertTrue(loaded.trained)
        self.assertEqual(loaded.config(), self.analyzer.config())
        self.assertEqual(loaded.result.test_metrics["accuracy"], self.result.test_metrics["accuracy"])
        for text in ["非常好用，推荐购买！", "质量很差，非常失望。"]:
            self.assertEqual(loaded.predict(text).label, self.analyzer.predict(text).label)
            self.assertAlmostEqual(loaded.predict(text).confidence, self.analyzer.predict(text).confidence, places=9)

    def test_save_untrained_raises(self):
        with self.assertRaises(RuntimeError):
            DataAnalyzer.create_default().save(os.path.join(self.tmp, "none.json"))

    def test_load_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            DataAnalyzer.load(os.path.join(self.tmp, "missing.json"))

    def test_bundled_model_file_is_loadable(self):
        self.assertTrue(os.path.exists(MODEL_PATH))
        loaded = DataAnalyzer.load(MODEL_PATH)
        self.assertEqual(loaded.result.feature_size, loaded.result.vocab_size)
        self.assertTrue(loaded.config()["use_negation"])


if __name__ == "__main__":
    unittest.main()
