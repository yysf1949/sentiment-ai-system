# -*- coding: utf-8 -*-
"""tests/test_feature.py —— 特征工程（词袋 / Bigram / 否定修饰 / 卡方选择）测试（16 个用例）。"""
import unittest

from sentiment_ai.feature import FeatureExtractor, chi_square_scores


class TestFeatureExtractor(unittest.TestCase):
    def test_unigram_counter(self):
        ex = FeatureExtractor()
        feats = ex._raw_features(["手机", "很", "流畅"])
        self.assertEqual(dict(feats), {"手机": 1, "很": 1, "流畅": 1})

    def test_negation_disabled_keeps_raw_tokens(self):
        ex = FeatureExtractor(use_negation=False)
        feats = ex._raw_features(["不", "好用"])
        self.assertEqual(dict(feats), {"不": 1, "好用": 1})

    def test_negation_enabled_replaces_negated_token(self):
        ex = FeatureExtractor(use_negation=True)
        feats = ex._raw_features(["不", "好用"])
        self.assertEqual(dict(feats), {"NOT_好用": 1})

    def test_negation_scope_spans_degree_word(self):
        ex = FeatureExtractor(use_negation=True)
        feats = ex._raw_features(["不", "太", "好用"])
        self.assertEqual(dict(feats), {"太": 1, "NOT_好用": 1})

    def test_negation_scope_ends_after_first_content_word(self):
        ex = FeatureExtractor(use_negation=True)
        feats = ex._raw_features(["不", "好用", "推荐"])
        self.assertEqual(dict(feats), {"NOT_好用": 1, "推荐": 1})

    def test_multiple_negations_each_take_effect(self):
        ex = FeatureExtractor(use_negation=True)
        feats = ex._raw_features(["不", "推荐", "不", "耐用"])
        self.assertEqual(dict(feats), {"NOT_推荐": 1, "NOT_耐用": 1})

    def test_bigram_features_appended(self):
        ex = FeatureExtractor(use_bigram=True)
        feats = ex._raw_features(["手机", "很", "流畅"])
        self.assertEqual(feats["手机_很"], 1)
        self.assertEqual(feats["很_流畅"], 1)
        self.assertEqual(feats["手机"], 1)

    def test_negation_and_bigram_combined(self):
        ex = FeatureExtractor(use_bigram=True, use_negation=True)
        feats = ex._raw_features(["不", "太", "好用"])
        self.assertIn("NOT_好用", feats)
        self.assertIn("不_太", feats)
        self.assertIn("太_好用", feats)

    def test_fit_builds_vocab_and_applies_min_freq(self):
        docs = [["好用", "流畅"], ["好用", "耐用"], ["差", "垃圾"]]
        ex = FeatureExtractor(min_freq=2).fit(docs)
        self.assertEqual(ex.vocab_, ["好用"])
        self.assertEqual(ex.feature_count(), 1)

    def test_transform_filters_unseen_features(self):
        ex = FeatureExtractor().fit([["好用", "流畅"]])
        feats = ex.transform(["好用", "没见过"])
        self.assertEqual(dict(feats), {"好用": 1})

    def test_transform_before_fit_keeps_all(self):
        ex = FeatureExtractor()
        self.assertEqual(dict(ex.transform(["任意"])), {"任意": 1})

    def test_transform_many_matches_loop(self):
        ex = FeatureExtractor().fit([["好用"], ["好用", "差"]])
        docs = [["好用"], ["差"]]
        self.assertEqual(ex.transform_many(docs), [ex.transform(d) for d in docs])

    def test_describe_and_feature_count(self):
        ex = FeatureExtractor(use_bigram=True).fit([["好用", "流畅"], ["好用"]])
        info = ex.describe()
        self.assertTrue(info["use_bigram"])
        self.assertEqual(info["vocab_size"], len(ex.vocab_))
        self.assertEqual(ex.feature_count(), len(ex.vocab_))

    def test_to_dict_from_dict_roundtrip(self):
        ex = FeatureExtractor(use_negation=True, use_bigram=True, min_freq=1).fit([["不", "好用"], ["好用"]])
        ex.select_chi2([{"NOT_好用": 1}, {"好用": 1}], ["负面", "正面"], k=1)
        clone = FeatureExtractor.from_dict(ex.to_dict())
        self.assertEqual(clone.vocab_, ex.vocab_)
        self.assertEqual(clone.selected_, ex.selected_)
        self.assertTrue(clone.use_negation)
        self.assertTrue(clone.use_bigram)


class TestChiSquare(unittest.TestCase):
    def test_informative_feature_scores_higher_than_noise(self):
        docs = [{"很好": 1, "的": 1}, {"很好": 1, "的": 1}, {"很好": 1, "的": 1},
                {"很差": 1, "的": 1}, {"很差": 1, "的": 1}, {"很差": 1, "的": 1}]
        labels = ["正面"] * 3 + ["负面"] * 3
        scores = chi_square_scores(docs, labels)
        self.assertGreater(scores["很好"], scores["的"])
        self.assertAlmostEqual(scores["的"], 0.0, places=4)

    def test_constant_feature_gets_zero_score(self):
        docs = [{"a": 1}, {"a": 1}]
        scores = chi_square_scores(docs, ["正面", "负面"])
        self.assertEqual(scores["a"], 0.0)

    def test_select_chi2_top_k_order_and_size(self):
        docs = [{"A": 1, "B": 1, "C": 1}, {"A": 1, "B": 1}, {"A": 1, "C": 1},
                {"D": 1}, {"D": 1, "E": 1}, {"E": 1}]
        labels = ["正面"] * 3 + ["负面"] * 3
        ex = FeatureExtractor()
        top = ex.select_chi2(docs, labels, k=2)
        self.assertEqual(len(top), 2)
        self.assertEqual(ex.feature_count(), 2)
        self.assertGreaterEqual(top[0][1], top[1][1])

    def test_select_chi2_k_larger_than_candidates_keeps_all(self):
        ex = FeatureExtractor()
        docs = [{"a": 1}, {"a": 1}, {"b": 1}]
        top = ex.select_chi2(docs, ["正面", "正面", "负面"], k=99)
        self.assertEqual(len(top), 2)
        self.assertEqual(ex.feature_count(), 2)

    def test_empty_inputs_return_empty_scores(self):
        self.assertEqual(chi_square_scores([], []), {})


if __name__ == "__main__":
    unittest.main()
