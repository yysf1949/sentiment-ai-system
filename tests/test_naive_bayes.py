# -*- coding: utf-8 -*-
"""tests/test_naive_bayes.py —— 自实现多项式朴素贝叶斯测试（15 个用例）。"""
import math
import unittest

from sentiment_ai.naive_bayes import MultinomialNB

X_TRAIN = [
    {"好": 2, "棒": 1}, {"好": 1}, {"棒": 2, "好": 1},
    {"差": 2}, {"差": 1, "垃圾": 1}, {"垃圾": 3},
]
Y_TRAIN = ["正面", "正面", "正面", "负面", "负面", "负面"]


class TestMultinomialNB(unittest.TestCase):
    def setUp(self):
        self.model = MultinomialNB(alpha=1.0).fit(X_TRAIN, Y_TRAIN)

    def test_fit_sets_sorted_classes_and_counts(self):
        self.assertEqual(self.model.classes_, ["正面", "负面"])
        self.assertEqual(self.model.class_doc_count_, {"正面": 3, "负面": 3})
        self.assertEqual(self.model.n_docs_, 6)
        self.assertEqual(self.model.vocab_, sorted({"好", "棒", "差", "垃圾"}))

    def test_prior_is_laplace_smoothed(self):
        self.assertAlmostEqual(self.model.log_prior_["正面"], math.log(4 / 8), places=9)

    def test_predict_separable_examples(self):
        preds = self.model.predict([{"好": 1, "棒": 1}, {"差": 1, "垃圾": 2}])
        self.assertEqual(preds, ["正面", "负面"])

    def test_predict_proba_sums_to_one(self):
        probs = self.model.predict_proba([{"好": 1}, {"差": 1, "垃圾": 1}])[0]
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=9)

    def test_log_proba_matches_proba(self):
        x = [{"棒": 2, "好": 1}]
        lp = self.model.predict_log_proba(x)[0]
        pr = self.model.predict_proba(x)[0]
        for c in self.model.classes_:
            self.assertAlmostEqual(math.exp(lp[c]), pr[c], places=9)

    def test_unknown_feature_is_ignored_falls_back_to_prior(self):
        model = MultinomialNB().fit([{"a": 1}, {"a": 1}, {"a": 1}, {"b": 1}], ["正面", "正面", "正面", "负面"])
        self.assertEqual(model.predict([{"从未见过的词": 3}]), ["正面"])

    def test_empty_feature_vector_predicts_majority_class(self):
        model = MultinomialNB().fit([{"a": 1}, {"a": 1}, {"a": 1}, {"b": 1}], ["正面", "正面", "正面", "负面"])
        self.assertEqual(model.predict([{}]), ["正面"])

    def test_alpha_changes_probabilities(self):
        m1 = MultinomialNB(alpha=0.1).fit(X_TRAIN, Y_TRAIN)
        m2 = MultinomialNB(alpha=5.0).fit(X_TRAIN, Y_TRAIN)
        p1 = m1.predict_proba([{"好": 1}])[0]["正面"]
        p2 = m2.predict_proba([{"好": 1}])[0]["正面"]
        self.assertNotAlmostEqual(p1, p2, places=4)

    def test_invalid_alpha_raises(self):
        with self.assertRaises(ValueError):
            MultinomialNB(alpha=0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            MultinomialNB().fit([{"a": 1}], ["正面", "负面"])

    def test_empty_training_raises(self):
        with self.assertRaises(ValueError):
            MultinomialNB().fit([], [])

    def test_most_informative_features_direction(self):
        weights = dict(self.model.most_informative_features(n=10, positive_class="正面", negative_class="负面"))
        self.assertGreater(weights["好"], 0)
        self.assertGreater(weights["棒"], 0)
        self.assertLess(weights["差"], 0)
        self.assertLess(weights["垃圾"], 0)

    def test_most_informative_features_limited_by_n(self):
        top = self.model.most_informative_features(n=2)
        self.assertEqual(len(top), 2)
        self.assertGreaterEqual(abs(top[0][1]), abs(top[1][1]))

    def test_single_class_model_predicts_that_class(self):
        model = MultinomialNB().fit([{"好": 1}, {"好": 2}], ["正面", "正面"])
        self.assertEqual(model.classes_, ["正面"])
        self.assertEqual(model.predict([{"好": 1}, {"其他": 1}]), ["正面", "正面"])
        self.assertEqual(model.most_informative_features(), [])

    def test_to_dict_from_dict_roundtrip(self):
        clone = MultinomialNB.from_dict(self.model.to_dict())
        docs = [{"好": 1}, {"差": 2}, {"棒": 1, "垃圾": 1}]
        self.assertEqual(clone.predict(docs), self.model.predict(docs))
        self.assertEqual(clone.classes_, self.model.classes_)
        self.assertEqual(clone.vocab_, self.model.vocab_)
        info = clone.describe()
        self.assertEqual(info["vocab_size"], 4)
        self.assertEqual(info["n_docs"], 6)


if __name__ == "__main__":
    unittest.main()
