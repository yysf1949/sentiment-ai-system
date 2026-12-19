# -*- coding: utf-8 -*-
"""SentimentAI —— 基于朴素贝叶斯的中文评论情感分析系统（核心包）。

模块划分（高内聚、低耦合）：
    reader.py       DataReader      数据读取与校验（CSV / TXT）
    tokenizer.py    Tokenizer       中文分词（正向最大匹配）、停用词过滤
    feature.py      FeatureExtractor 特征工程（词袋 / Bigram / 否定修饰 / 卡方选择）
    naive_bayes.py  MultinomialNB   多项式朴素贝叶斯分类器（自实现）
    evaluator.py    评估函数        混淆矩阵、P/R/F1、分层 K 折划分
    analyzer.py     DataAnalyzer    训练、评估、预测、交叉验证、消融实验、模型持久化
    exporter.py     ResultExporter  预测结果 / HTML 报告 / 图表导出
"""

__version__ = "1.0.0"
__all__ = ["reader", "tokenizer", "feature", "naive_bayes", "evaluator", "analyzer", "exporter"]
