# -*- coding: utf-8 -*-
"""run_console.py —— SentimentAI 命令行演示（用于运行结果截图与快速自验）

用法：
    python run_console.py --part 1   # 环境信息与项目结构
    python run_console.py --part 2   # 数据总览：语料统计、样例、词典与停用词规模
    python run_console.py --part 3   # 模型训练与留出测试集评估（混淆矩阵、指标）
    python run_console.py --part 4   # 消融实验：不同特征策略的对比
    python run_console.py --part 5   # 5 折交叉验证
    python run_console.py --part 6   # 单条预测 + 批量预测 + 导出全部结果文件
    python run_console.py --part 7   # 全量单元测试：python -m unittest discover -s tests
    python run_console.py --part 8   # 单元测试明细：tests.test_naive_bayes（-v）
    python run_console.py --part 9   # 单元测试明细：tests.test_analyzer（-v）
"""
import argparse
import os
import platform
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sentiment_ai import evaluator as ev
from sentiment_ai.analyzer import MODEL_PATH, DataAnalyzer
from sentiment_ai.exporter import ResultExporter
from sentiment_ai.reader import DataReader

REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def _py_files():
    items = []
    for root, dirs, files in os.walk(BASE_DIR):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "reports", "models")]
        for f in sorted(files):
            if f.endswith(".py"):
                full = os.path.join(root, f)
                with open(full, "r", encoding="utf-8") as fp:
                    n = sum(1 for _ in fp)
                items.append((os.path.relpath(full, BASE_DIR).replace("\\", "/"), n))
    return items


def part_env():
    print("Python 版本：%s" % sys.version.split()[0])
    print("操作系统：%s %s（%s）" % (platform.system(), platform.release(), platform.machine()))
    print("解释器路径：%s" % sys.executable)
    print("第三方依赖：仅标准库 + Pillow（图表绘制与测试校验）")
    files = _py_files()
    total = sum(n for _, n in files)
    print()
    print("%-34s %6s" % ("源程序文件", "行数"))
    print("-" * 44)
    for name, n in files:
        print("%-34s %6d" % (name, n))
    print("-" * 44)
    print("%-34s %6d" % ("合计（%d 个 .py 文件）" % len(files), total))
    print()
    print("模型文件：models/sentiment_nb.json（%s）" % (
        "%.1f KB" % (os.path.getsize(MODEL_PATH) / 1024.0) if os.path.exists(MODEL_PATH) else "尚未生成"))
    print("数据文件：%s" % "，".join(sorted(os.listdir(os.path.join(BASE_DIR, "data")))))


def part_data():
    reader = DataReader()
    samples = reader.read_reviews()
    st = DataReader.describe(samples)
    print("【标注语料 data/reviews.csv】")
    print("样本总数：%d 条    类别分布：%s（占比 %s）" % (st["total"], st["labels"], st["label_ratio"]))
    print("平均长度：%.2f 字    最短 %d 字    最长 %d 字    重复文本：%d 条" % (
        st["avg_len"], st["min_len"], st["max_len"], st["duplicates"]))
    for s in samples[:3]:
        print("  [%s] %s  →  %s" % (s.id, s.text, s.label))
    print()
    texts = reader.read_texts()
    ts = DataReader.describe_texts(texts)
    print("【待预测文本 data/test_reviews.txt】")
    print("待预测评论：%d 条    平均长度：%.2f 字    最长 %d 字" % (ts["total"], ts["avg_len"], ts["max_len"]))
    for i, t in enumerate(texts[:3], 1):
        print("  (%d) %s" % (i, t))
    print()
    words = reader.read_words("dict.txt")
    stops = reader.read_words("stopwords.txt")
    print("【词典与停用词】")
    print("领域词典 data/dict.txt：%d 个词，最长词 %d 字；停用词表：%d 个" % (
        len(words), max(len(w) for w in words), len(stops)))
    print("样词：" + "、".join(words[:12]) + " …")


def part_train():
    analyzer = DataAnalyzer.create_default()
    res = analyzer.train(save_model_path=MODEL_PATH)
    print("模型配置：%s" % analyzer.config_text())
    print("模型结构：多项式朴素贝叶斯（Laplace 平滑 α=%.1f，对数域计算）" % res.config["alpha"])
    print("数据划分：训练集 %d 条 / 测试集 %d 条（分层留出，随机种子 42）" % (res.train_size, res.test_size))
    how = "经卡方选择后入模 %d 维" % res.feature_size if res.feature_size != res.vocab_size else "全部入模 %d 维" % res.feature_size
    print("特征规模：词表 %d 维，%s；训练耗时 %.3f s，评估耗时 %.3f s" % (
        res.vocab_size, how, res.train_seconds, res.eval_seconds))
    print("训练集准确率：%.4f" % res.train_accuracy)
    print()
    print("【混淆矩阵】（行=真实类别，列=预测类别）")
    labs = res.confusion["labels"]
    print("            " + "".join("%12s" % ("预测:" + l) for l in labs))
    for i, l in enumerate(labs):
        print("  %-10s" % ("真实:" + l) + "".join("%12d" % v for v in res.confusion["matrix"][i]))
    print()
    print("【测试集分类指标】")
    print(ev.report_text(res.test_metrics))
    print()
    print("【最具区分度的特征 TOP8】log P(f|正面) − log P(f|负面)")
    for f, w in res.top_features[:8]:
        print("  %-14s %+.4f    %s" % (f, w, "更偏向正面" if w > 0 else "更偏向负面"))
    print()
    print("【卡方得分 TOP8】")
    if res.chi2_top:
        for f, s in res.chi2_top[:8]:
            print("  %-14s %.2f" % (f, s))
    else:
        print("  （当前配置未启用卡方特征选择，select_k=None；启用后可在此查看得分最高的特征）")


def part_ablation():
    analyzer = DataAnalyzer.create_default()
    rows = analyzer.ablation()
    print("消融实验（同一数据划分：训练 800 / 测试 200；5 组配置仅改变特征策略）")
    print()
    print("%-28s %8s %8s %14s %8s %8s %8s" % ("配置", "留出准确率", "宏F1", "5折CV准确率", "词表维度", "入模特征", "训练(s)"))
    print("-" * 92)
    for r in rows:
        print("%-28s %8.4f %8.4f %7.4f±%-.4f %8d %8d %8.3f" % (
            r["name"], r["accuracy"], r["macro_f1"], r["cv_accuracy"], r["cv_std"],
            r["vocab_size"], r["feature_size"], r["train_seconds"]))
    print("-" * 92)
    base, bi, neg, full = rows[0], rows[1], rows[2], rows[-1]
    print("结论：")
    print("  1) 否定修饰特征（C）把 5 折 CV 准确率由 %.2f%% 提升到 %.2f%%（%+.2f 个百分点），留出集由 %.2f%% 到 %.2f%%，" % (
        base["cv_accuracy"] * 100, neg["cv_accuracy"] * 100, (neg["cv_accuracy"] - base["cv_accuracy"]) * 100,
        base["accuracy"] * 100, neg["accuracy"] * 100))
    print("     说明“不/没/不太 + 好评词”造成的语义翻转是基线模型的主要错误来源，最终模型采用配置 C；")
    print("  2) Bigram（B/D）把词表从 %d 维膨胀到 %d / %d 维，CV 准确率反而下降 %.2f / %.2f 个百分点，" % (
        base["vocab_size"], bi["vocab_size"], rows[3]["vocab_size"],
        (base["cv_accuracy"] - bi["cv_accuracy"]) * 100, (base["cv_accuracy"] - rows[3]["cv_accuracy"]) * 100))
    print("     小语料下稀疏搭配特征泛化不足，因此最终模型不启用 Bigram；")
    print("  3) 卡方特征选择（E，Top-%d）把 %d 维压缩到 %d 维（-%0.1f%%），CV 准确率 %.2f%% 与 C 的 %.2f%% 相差 %.2f 个百分点，" % (
        150, neg["vocab_size"], full["feature_size"], (1 - full["feature_size"] / neg["vocab_size"]) * 100,
        full["cv_accuracy"] * 100, neg["cv_accuracy"] * 100, (neg["cv_accuracy"] - full["cv_accuracy"]) * 100))
    print("     是精度与维度之间的折中，作为可选降维开关保留（select_k=150 可启用）。")


def part_cv():
    analyzer = DataAnalyzer.create_default()
    cv = analyzer.cross_validate(k=5)
    print("5 折分层交叉验证（每折独立重建分词统计之外的词表、卡方选择与分类器，避免信息泄漏）")
    print()
    print("%-8s %10s %10s %10s %10s" % ("折次", "训练集", "测试集", "准确率", "宏F1"))
    print("-" * 54)
    for f in cv["folds"]:
        print("第 %d 折  %10d %10d %10.4f %10.4f" % (f["fold"], f["train"], f["test"], f["accuracy"], f["macro_f1"]))
    print("-" * 54)
    print("平均结果：准确率 %.4f ± %.4f，宏 F1 %.4f ± %.4f" % (
        cv["accuracy_mean"], cv["accuracy_std"], cv["macro_f1_mean"], cv["macro_f1_std"]))


def part_predict():
    analyzer = DataAnalyzer.load(MODEL_PATH)
    examples = [
        "非常好用，已经推荐给朋友了！",
        "质量很差，太失望了，不推荐购买！",
        "这个手机不太好用，电池也不耐用。",
        "外观很漂亮，但是做工有点粗糙，续航也不耐用，整体有点失望。",
    ]
    print("【单条预测演示】")
    for text in examples:
        p = analyzer.predict(text)
        print("评论：%s" % text)
        print("  分词：%s" % " / ".join(p.tokens))
        print("  特征：%s" % "，".join("%s=%d" % (k, v) for k, v in sorted(p.features.items())))
        print("  结论：%s（置信度 %.2f%%；正面 %.2f%% / 负面 %.2f%%）" % (
            p.label, p.confidence * 100, p.proba.get("正面", 0) * 100, p.proba.get("负面", 0) * 100))
        print("  关键词贡献：%s" % "，".join("%s(%+.2f)" % (f, w) for f, w in p.contributors[:4]))
        print()
    preds = analyzer.predict_file()
    print("【批量预测 data/test_reviews.txt】共 %d 条，前 8 条结果：" % len(preds))
    for i, p in enumerate(preds[:8], 1):
        print("  (%2d) %-6s %.2f%%  %s" % (i, p.label, p.confidence * 100, p.text))
    exporter = ResultExporter(REPORTS_DIR)
    files = exporter.export_all(analyzer.result, preds, cv=analyzer.cross_validate(k=5), ablation=analyzer.ablation())
    print()
    print("【导出结果文件到 reports/】")
    for f in files:
        print("  %-28s %8.1f KB" % (os.path.basename(f), os.path.getsize(f) / 1024.0))


def _run_tests(names=(), verbosity=1, cmd_hint=""):
    if cmd_hint:
        print("$ " + cmd_hint)
        print()
    loader = unittest.TestLoader()
    if names:
        suite = loader.loadTestsFromNames(names)
    else:
        suite = loader.discover(os.path.join(BASE_DIR, "tests"), top_level_dir=BASE_DIR)
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    print()
    print("小结：共运行 %d 个用例，失败 %d 个，错误 %d 个 → %s" % (
        result.testsRun, len(result.failures), len(result.errors),
        "全部通过（OK）" if result.wasSuccessful() else "存在失败"))
    return result.wasSuccessful()


def part_test_all():
    _run_tests(verbosity=1, cmd_hint="python -m unittest discover -s tests")


def part_test_nb():
    _run_tests(["tests.test_naive_bayes"], verbosity=2,
               cmd_hint="python -m unittest tests.test_naive_bayes -v")


def part_test_analyzer():
    _run_tests(["tests.test_analyzer"], verbosity=2,
               cmd_hint="python -m unittest tests.test_analyzer -v")


PARTS = {
    "1": part_env,
    "2": part_data,
    "3": part_train,
    "4": part_ablation,
    "5": part_cv,
    "6": part_predict,
    "7": part_test_all,
    "8": part_test_nb,
    "9": part_test_analyzer,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS.keys()), default=None)
    parser.add_argument("--hold", action="store_true", help="运行结束后保持窗口不关闭（用于截图）")
    parser.add_argument("--title", default=None, help="设置控制台窗口标题与大小（用于截图）")
    args = parser.parse_args()
    if args.title:
        import ctypes
        title_name, _, lines = args.title.partition(":")
        lines = int(lines) if lines.isdigit() else 44
        os.system("mode con cols=122 lines=%d" % lines)
        ctypes.windll.kernel32.SetConsoleTitleW(title_name)
    if args.part:
        PARTS[args.part]()
    if args.hold:
        try:
            input()
        except EOFError:
            pass


if __name__ == "__main__":
    main()
