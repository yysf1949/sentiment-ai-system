# -*- coding: utf-8 -*-
"""tests/test_evaluator.py —— 评估指标与数据划分测试（16 个用例）。"""
import unittest

from sentiment_ai import evaluator as ev


class TestMetrics(unittest.TestCase):
    def test_accuracy_score(self):
        self.assertEqual(ev.accuracy_score(["正", "负", "正", "负"], ["正", "负", "负", "负"]), 0.75)
        self.assertEqual(ev.accuracy_score([], []), 0.0)

    def test_confusion_matrix_layout(self):
        cm = ev.confusion_matrix(["正面", "正面", "负面", "负面"], ["正面", "负面", "负面", "负面"],
                                 labels=["正面", "负面"])
        self.assertEqual(cm["labels"], ["正面", "负面"])
        self.assertEqual(cm["matrix"], [[1, 1], [0, 2]])

    def test_confusion_matrix_length_mismatch(self):
        with self.assertRaises(ValueError):
            ev.confusion_matrix(["a"], ["a", "b"])

    def test_precision_recall_f1_known_values(self):
        y_true = ["正", "正", "正", "负", "负", "负"]
        y_pred = ["正", "正", "负", "负", "负", "正"]
        r = ev.precision_recall_f1(y_true, y_pred, "正")
        self.assertEqual(r["tp"], 2)
        self.assertEqual(r["fp"], 1)
        self.assertEqual(r["fn"], 1)
        self.assertAlmostEqual(r["precision"], 2 / 3, places=4)
        self.assertAlmostEqual(r["recall"], 2 / 3, places=4)
        self.assertAlmostEqual(r["f1"], 2 / 3, places=4)
        self.assertEqual(r["support"], 3)

    def test_precision_recall_f1_zero_division_safe(self):
        r = ev.precision_recall_f1(["正", "正"], ["负", "负"], "正")
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (0.0, 0.0, 0.0))

    def test_classification_report_structure(self):
        rep = ev.classification_report(["正", "正", "负", "负"], ["正", "负", "负", "负"],
                                       labels=["正", "负"])
        self.assertEqual(rep["n"], 4)
        self.assertEqual(rep["accuracy"], 0.75)
        self.assertEqual(set(rep["per_class"].keys()), {"正", "负"})
        self.assertIn("macro", rep)
        self.assertIn("weighted", rep)

    def test_macro_and_weighted_average(self):
        y_true = ["正", "正", "正", "负"]
        y_pred = ["正", "正", "负", "负"]
        rep = ev.classification_report(y_true, y_pred, labels=["正", "负"])
        f_pos = rep["per_class"]["正"]["f1"]
        f_neg = rep["per_class"]["负"]["f1"]
        self.assertAlmostEqual(rep["macro"]["f1"], round((f_pos + f_neg) / 2, 4), places=4)
        weighted = (f_pos * 3 + f_neg * 1) / 4
        self.assertAlmostEqual(rep["weighted"]["f1"], round(weighted, 4), places=4)

    def test_report_text_contains_labels_and_accuracy(self):
        rep = ev.classification_report(["正", "负"], ["正", "负"], labels=["正", "负"])
        text = ev.report_text(rep)
        self.assertIn("准确率", text)
        self.assertIn("宏平均", text)
        self.assertIn("加权平均", text)

    def test_report_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ev.classification_report(["正"], ["正", "负"])


class TestSplits(unittest.TestCase):
    def setUp(self):
        self.labels = ["正面"] * 50 + ["负面"] * 30

    def test_stratified_split_disjoint_and_complete(self):
        train, test = ev.stratified_split_indices(self.labels, test_ratio=0.2, seed=1)
        self.assertEqual(len(set(train) & set(test)), 0)
        self.assertEqual(sorted(train + test), list(range(80)))

    def test_stratified_split_keeps_ratio(self):
        train, test = ev.stratified_split_indices(self.labels, test_ratio=0.2, seed=1)
        pos_test = sum(1 for i in test if self.labels[i] == "正面")
        neg_test = sum(1 for i in test if self.labels[i] == "负面")
        self.assertEqual(pos_test, 10)
        self.assertEqual(neg_test, 6)

    def test_stratified_split_deterministic(self):
        a = ev.stratified_split_indices(self.labels, 0.2, seed=7)
        b = ev.stratified_split_indices(self.labels, 0.2, seed=7)
        c = ev.stratified_split_indices(self.labels, 0.2, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_stratified_split_invalid_ratio(self):
        with self.assertRaises(ValueError):
            ev.stratified_split_indices(self.labels, test_ratio=1.5)

    def test_stratified_kfold_covers_every_sample_once(self):
        splits = ev.stratified_kfold_indices(self.labels, k=5, seed=3)
        self.assertEqual(len(splits), 5)
        all_test = []
        for train_idx, test_idx in splits:
            all_test.extend(test_idx)
            self.assertEqual(len(set(train_idx) & set(test_idx)), 0)
            self.assertEqual(len(train_idx) + len(test_idx), 80)
        self.assertEqual(sorted(all_test), list(range(80)))

    def test_stratified_kfold_balances_classes(self):
        splits = ev.stratified_kfold_indices(self.labels, k=5, seed=3)
        for _, test_idx in splits:
            pos = sum(1 for i in test_idx if self.labels[i] == "正面")
            self.assertEqual(pos, 10)

    def test_stratified_kfold_invalid_k(self):
        with self.assertRaises(ValueError):
            ev.stratified_kfold_indices(self.labels, k=1)
        with self.assertRaises(ValueError):
            ev.stratified_kfold_indices(["正面", "负面"], k=2)


if __name__ == "__main__":
    unittest.main()
