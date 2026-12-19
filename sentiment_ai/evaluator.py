# -*- coding: utf-8 -*-
"""评估模块：混淆矩阵、精确率/召回率/F1、分层 K 折与分层留出划分。

所有指标均为纯 Python 实现，避免依赖第三方科学计算库：
    Precision(c) = TP / (TP + FP)
    Recall(c)    = TP / (TP + FN)
    F1(c)        = 2 · P · R / (P + R)
    Macro-F1     = 各类别 F1 的算术平均
    Weighted-F1  = 以各类别支持度（真实样本数）为权的 F1 加权平均
"""
import random
from typing import Dict, List, Optional, Sequence, Tuple


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str],
                     labels: Optional[Sequence[str]] = None) -> Dict:
    """返回 {"labels": [...], "matrix": [[...]]}，行列均按 labels 顺序。"""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度不一致")
    labs = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    index = {l: i for i, l in enumerate(labs)}
    matrix = [[0] * len(labs) for _ in labs]
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            matrix[index[t]][index[p]] += 1
    return {"labels": labs, "matrix": matrix}


def accuracy_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return round(correct / len(y_true), 6)


def precision_recall_f1(y_true: Sequence[str], y_pred: Sequence[str], label: str) -> Dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
    support = tp + fn
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "support": support, "tp": tp, "fp": fp, "fn": fn}


def classification_report(y_true: Sequence[str], y_pred: Sequence[str],
                          labels: Optional[Sequence[str]] = None) -> Dict:
    """汇总整体与各类别指标。"""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度不一致")
    labs = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    per_class = {l: precision_recall_f1(y_true, y_pred, l) for l in labs}
    n = len(y_true)
    macro = {
        "precision": round(sum(per_class[l]["precision"] for l in labs) / len(labs), 4) if labs else 0.0,
        "recall": round(sum(per_class[l]["recall"] for l in labs) / len(labs), 4) if labs else 0.0,
        "f1": round(sum(per_class[l]["f1"] for l in labs) / len(labs), 4) if labs else 0.0,
    }
    total_support = sum(per_class[l]["support"] for l in labs)
    weighted = {
        "precision": round(sum(per_class[l]["precision"] * per_class[l]["support"] for l in labs) / total_support, 4) if total_support else 0.0,
        "recall": round(sum(per_class[l]["recall"] * per_class[l]["support"] for l in labs) / total_support, 4) if total_support else 0.0,
        "f1": round(sum(per_class[l]["f1"] * per_class[l]["support"] for l in labs) / total_support, 4) if total_support else 0.0,
    }
    return {"n": n, "labels": labs, "accuracy": accuracy_score(y_true, y_pred),
            "per_class": per_class, "macro": macro, "weighted": weighted}


def report_text(report: Dict) -> str:
    """把 classification_report 渲染为对齐的文本表格。"""
    lines = ["%-10s %10s %10s %10s %8s" % ("类别", "精确率", "召回率", "F1", "样本数")]
    for l in report["labels"]:
        c = report["per_class"][l]
        lines.append("%-10s %10.4f %10.4f %10.4f %8d" % (l, c["precision"], c["recall"], c["f1"], c["support"]))
    m, w = report["macro"], report["weighted"]
    lines.append("%-10s %10.4f %10.4f %10.4f %8d" % ("宏平均", m["precision"], m["recall"], m["f1"], report["n"]))
    lines.append("%-10s %10.4f %10.4f %10.4f %8d" % ("加权平均", w["precision"], w["recall"], w["f1"], report["n"]))
    lines.append("准确率(Accuracy)：%.4f（%d 条样本）" % (report["accuracy"], report["n"]))
    return "\n".join(lines)


def stratified_kfold_indices(labels: Sequence[str], k: int = 5, seed: int = 42) -> List[Tuple[List[int], List[int]]]:
    """分层 K 折：按类别分组、组内打乱后轮流分配到各折，使每折类别比例接近总体。"""
    n = len(labels)
    if k < 2:
        raise ValueError("k 必须 >= 2")
    groups: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, []).append(i)
    if any(len(g) < k for g in groups.values()):
        raise ValueError("每个类别的样本数都必须 >= k（k=%d）" % k)
    rng = random.Random(seed)
    folds: List[List[int]] = [[] for _ in range(k)]
    for lab in sorted(groups):
        idx = list(groups[lab])
        rng.shuffle(idx)
        for j, pos in enumerate(idx):
            folds[j % k].append(pos)
    result = []
    for i in range(k):
        test_idx = sorted(folds[i])
        test_set = set(test_idx)
        train_idx = [j for j in range(n) if j not in test_set]
        result.append((train_idx, test_idx))
    return result


def stratified_split_indices(labels: Sequence[str], test_ratio: float = 0.2, seed: int = 42) -> Tuple[List[int], List[int]]:
    """分层留出划分：每个类别按比例抽取测试样本（至少 1 条，且训练集至少留 1 条）。"""
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio 必须位于 (0, 1)")
    groups: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, []).append(i)
    rng = random.Random(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for lab in sorted(groups):
        idx = list(groups[lab])
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * test_ratio))
        if n >= 2:
            n_test = max(1, min(n_test, n - 1))
        else:
            n_test = 0
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    return sorted(train_idx), sorted(test_idx)
