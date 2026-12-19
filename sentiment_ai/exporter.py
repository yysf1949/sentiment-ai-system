# -*- coding: utf-8 -*-
"""结果展示与导出模块：ResultExporter

负责把分析结果以“清晰、规范”的形式展示与保存：
    * save_predictions_csv  预测结果 CSV（Excel 可直接打开，utf-8-sig 编码）
    * save_metrics_png      测试集评估指标柱状图（PIL 绘制）
    * save_confusion_png    混淆矩阵热力图（PIL 绘制）
    * save_ablation_png     消融实验对比图（PIL 绘制）
    * save_report_html      自包含 HTML 评估报告
    * save_text_report      纯文本评估摘要
"""
import csv
import html
import os
from typing import Dict, List, Optional, Sequence

from PIL import Image, ImageDraw, ImageFont

from .analyzer import Prediction, TrainingResult

FONT_REGULAR = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"

COLORS = {
    "navy": "#1F3A5F", "blue": "#2E75B6", "blue_light": "#9DC3E6", "green": "#548235",
    "green_light": "#A9D18E", "orange": "#C55A11", "red": "#C0392B", "gray": "#6B7A8A",
    "grid": "#DDE3EA", "text": "#1F2937", "bg": "#FFFFFF",
}


def _font(size: int, bold: bool = False):
    path = FONT_BOLD if bold else FONT_REGULAR
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.truetype(FONT_REGULAR, size)


def _text_w(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0]


class ResultExporter:
    """结果导出器：所有方法只需传入结果对象与输出路径即可完成导出。"""

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def path(self, filename: str) -> str:
        return os.path.join(self.out_dir, filename)

    # ------------------------------------------------------------------ CSV
    def save_predictions_csv(self, predictions: Sequence[Prediction], filename: str = "predictions.csv") -> str:
        path = self.path(filename)
        classes = sorted({c for p in predictions for c in p.proba}) or ["正面", "负面"]
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            header = ["序号", "评论文本", "预测标签", "置信度"] + ["%s概率" % c for c in classes] + ["关键词贡献TOP3"]
            writer.writerow(header)
            for i, p in enumerate(predictions, 1):
                top = "；".join("%s(%+.2f)" % (feat, w) for feat, w in p.contributors[:3])
                writer.writerow([i, p.text, p.label, "%.4f" % p.confidence] +
                                ["%.4f" % p.proba.get(c, 0.0) for c in classes] + [top])
        return path

    # ------------------------------------------------------------------ 图表
    def save_metrics_png(self, result: TrainingResult, filename: str = "metrics.png") -> str:
        m = result.test_metrics
        items = [
            ("准确率", m["accuracy"]),
            ("宏精确率", m["macro"]["precision"]),
            ("宏召回率", m["macro"]["recall"]),
            ("宏 F1", m["macro"]["f1"]),
        ]
        w, h = 920, 460
        img = Image.new("RGB", (w, h), "#FFFFFF")
        d = ImageDraw.Draw(img)
        f_title, f_label, f_val, f_tick = _font(26, True), _font(17), _font(18, True), _font(14)
        d.text((40, 22), "测试集评估指标", font=f_title, fill=COLORS["navy"])
        d.text((40, 62), "留出测试集 %d 条 / 训练集 %d 条 / 入模特征 %d 维" % (
            result.test_size, result.train_size, result.feature_size),
               font=f_tick, fill=COLORS["gray"])
        left, right, top, bottom = 86, w - 46, 108, h - 62
        plot_w, plot_h = right - left, bottom - top
        # 网格与刻度
        for i in range(6):
            val = i * 0.2
            y = bottom - plot_h * val
            d.line([(left, y), (right, y)], fill=COLORS["grid"], width=1)
            d.text((left - 50, y - 9), "%.1f" % val, font=f_tick, fill=COLORS["gray"])
        palette = ["#2E75B6", "#5B9BD5", "#548235", "#C55A11"]
        n = len(items)
        slot = plot_w / n
        bar_w = 92
        for i, (name, val) in enumerate(items):
            cx = left + slot * (i + 0.5)
            x1, x2 = cx - bar_w / 2, cx + bar_w / 2
            y1 = bottom - plot_h * max(0.0, min(1.0, val))
            d.rounded_rectangle([x1, y1, x2, bottom], radius=6, fill=palette[i % len(palette)])
            txt = "%.2f%%" % (val * 100)
            tw = _text_w(d, txt, f_val)
            d.text((cx - tw / 2, y1 - 30), txt, font=f_val, fill=COLORS["navy"])
            nw = _text_w(d, name, f_label)
            d.text((cx - nw / 2, bottom + 14), name, font=f_label, fill=COLORS["text"])
        d.line([(left, bottom), (right, bottom)], fill=COLORS["gray"], width=2)
        path = self.path(filename)
        img.save(path)
        return path

    def save_confusion_png(self, confusion: Dict, filename: str = "confusion.png") -> str:
        labels = confusion["labels"]
        matrix = confusion["matrix"]
        n = len(labels)
        cell = 150
        pad_l, pad_t, pad_r, pad_b = 150, 112, 60, 80
        f_title, f_lab, f_cell, f_pct, f_axis = _font(24, True), _font(19, True), _font(34, True), _font(15), _font(17)
        title = "混淆矩阵（测试集，行=真实类别，列=预测类别）"
        probe = ImageDraw.Draw(Image.new("RGB", (10, 10), "#FFFFFF"))
        title_w = _text_w(probe, title, f_title)
        w = max(pad_l + cell * n + pad_r + 16, int(title_w) + 80)
        h = pad_t + cell * n + pad_b
        img = Image.new("RGB", (w, h), "#FFFFFF")
        d = ImageDraw.Draw(img)
        d.text(((w - title_w) / 2, 20), title, font=f_title, fill=COLORS["navy"])
        for j, lab in enumerate(labels):
            tw = _text_w(d, "预测：" + lab, f_axis)
            d.text((pad_l + cell * j + (cell - tw) / 2, pad_t - 34), "预测：" + lab, font=f_axis, fill=COLORS["gray"])
        for i, lab in enumerate(labels):
            row_sum = sum(matrix[i]) or 1
            d.text((18, pad_t + cell * i + cell / 2 - 12), "真实：" + lab, font=f_axis, fill=COLORS["gray"])
            for j in range(n):
                val = matrix[i][j]
                ratio = val / row_sum
                # 白 -> 深蓝 渐变
                base = (0x2E, 0x75, 0xB6)
                r = int(255 - (255 - base[0]) * ratio)
                g = int(255 - (255 - base[1]) * ratio)
                b = int(255 - (255 - base[2]) * ratio)
                x1, y1 = pad_l + cell * j, pad_t + cell * i
                d.rounded_rectangle([x1 + 4, y1 + 4, x1 + cell - 4, y1 + cell - 4], radius=10, fill=(r, g, b))
                txt = str(val)
                tw = _text_w(d, txt, f_cell)
                color = "#FFFFFF" if ratio > 0.55 else COLORS["navy"]
                d.text((x1 + (cell - tw) / 2, y1 + 28), txt, font=f_cell, fill=color)
                pct = "%.1f%%" % (ratio * 100)
                tw2 = _text_w(d, pct, f_pct)
                d.text((x1 + (cell - tw2) / 2, y1 + 88), pct, font=f_pct, fill=color)
        path = self.path(filename)
        img.save(path)
        return path

    def save_ablation_png(self, ablation: Sequence[dict], filename: str = "ablation.png") -> str:
        n = len(ablation)
        row_h = 92
        w = 1080
        h = 128 + row_h * n + 46
        img = Image.new("RGB", (w, h), "#FFFFFF")
        d = ImageDraw.Draw(img)
        f_title, f_name, f_val, f_leg = _font(25, True), _font(16), _font(15, True), _font(15)
        d.text((36, 20), "消融实验：不同特征策略的测试集表现", font=f_title, fill=COLORS["navy"])
        # 图例
        lx = w - 400
        d.rounded_rectangle([lx, 30, lx + 16, 46], radius=3, fill=COLORS["blue"])
        d.text((lx + 24, 27), "准确率", font=f_leg, fill=COLORS["text"])
        d.rounded_rectangle([lx + 110, 30, lx + 126, 46], radius=3, fill=COLORS["green"])
        d.text((lx + 134, 27), "宏 F1", font=f_leg, fill=COLORS["text"])
        name_w = 330
        left = 36 + name_w
        right = w - 96
        plot_w = right - left
        top = 96
        # 纵向刻度（0~100%）
        for i in range(6):
            val = i * 0.2
            x = left + plot_w * val
            d.line([(x, top - 10), (x, top + row_h * n + 6)], fill=COLORS["grid"], width=1)
            d.text((x - 16, top + row_h * n + 12), "%d%%" % int(val * 100), font=f_leg, fill=COLORS["gray"])
        for i, row in enumerate(ablation):
            y = top + row_h * i + 14
            name = row["name"]
            if len(name) > 24:
                name = name[:23] + "…"
            d.text((36, y + 16), name, font=f_name, fill=COLORS["text"])
            acc, f1 = row["accuracy"], row["macro_f1"]
            bar_h = 22
            # 准确率
            x2 = left + plot_w * acc
            d.rounded_rectangle([left, y, max(left + 3, x2), y + bar_h], radius=4, fill=COLORS["blue"])
            d.text((x2 + 8, y - 1), "%.2f%%" % (acc * 100), font=f_val, fill=COLORS["navy"])
            # 宏 F1
            y2 = y + 28
            x3 = left + plot_w * f1
            d.rounded_rectangle([left, y2, max(left + 3, x3), y2 + bar_h], radius=4, fill=COLORS["green"])
            d.text((x3 + 8, y2 - 1), "%.2f%%" % (f1 * 100), font=f_val, fill=COLORS["green"])
        path = self.path(filename)
        img.save(path)
        return path

    # ------------------------------------------------------------------ HTML 报告
    def save_report_html(self, result: TrainingResult, filename: str = "evaluation_report.html",
                         cv: Optional[dict] = None, ablation: Optional[Sequence[dict]] = None,
                         title: str = "SentimentAI 评估报告") -> str:
        e = html.escape
        m = result.test_metrics
        rows = ""
        for lab in result.classes:
            c = m["per_class"][lab]
            rows += ("<tr><td>%s</td><td>%.4f</td><td>%.4f</td><td>%.4f</td><td>%d</td></tr>" %
                     (e(lab), c["precision"], c["recall"], c["f1"], c["support"]))
        rows += ("<tr class='sum'><td>宏平均</td><td>%.4f</td><td>%.4f</td><td>%.4f</td><td>%d</td></tr>" %
                 (m["macro"]["precision"], m["macro"]["recall"], m["macro"]["f1"], m["n"]))
        rows += ("<tr class='sum'><td>加权平均</td><td>%.4f</td><td>%.4f</td><td>%.4f</td><td>%d</td></tr>" %
                 (m["weighted"]["precision"], m["weighted"]["recall"], m["weighted"]["f1"], m["n"]))
        conf = result.confusion
        conf_head = "".join("<th>预测：%s</th>" % e(l) for l in conf["labels"])
        conf_rows = ""
        for i, lab in enumerate(conf["labels"]):
            cells = "".join("<td>%d</td>" % v for v in conf["matrix"][i])
            conf_rows += "<tr><th>真实：%s</th>%s</tr>" % (e(lab), cells)
        top_rows = "".join("<tr><td>%s</td><td>%+.4f</td></tr>" % (e(f), w) for f, w in result.top_features[:10])
        chi_rows = "".join("<tr><td>%s</td><td>%.4f</td></tr>" % (e(f), s) for f, s in result.chi2_top[:10])
        cv_html = ""
        if cv:
            fold_rows = "".join("<tr><td>第 %d 折</td><td>%d</td><td>%d</td><td>%.4f</td><td>%.4f</td></tr>" %
                                (f["fold"], f["train"], f["test"], f["accuracy"], f["macro_f1"]) for f in cv["folds"])
            cv_html = ("<h2>%d 折交叉验证</h2><table><tr><th>折次</th><th>训练集</th><th>测试集</th><th>准确率</th><th>宏 F1</th></tr>%s</table>"
                       "<p class='note'>准确率 %.4f ± %.4f，宏 F1 %.4f ± %.4f（均值 ± 标准差）</p>" %
                       (cv["k"], fold_rows, cv["accuracy_mean"], cv["accuracy_std"], cv["macro_f1_mean"], cv["macro_f1_std"]))
        ablation_html = ""
        if ablation:
            has_cv = all("cv_accuracy" in r for r in ablation)
            ab_rows = "".join(
                "<tr><td>%s</td><td>%.4f</td><td>%.4f</td>%s<td>%d</td><td>%d</td><td>%.3fs</td></tr>" %
                (e(r["name"]), r["accuracy"], r["macro_f1"],
                 ("<td>%.4f ± %.4f</td>" % (r["cv_accuracy"], r.get("cv_std", 0.0))) if has_cv else "",
                 r["vocab_size"], r["feature_size"], r["train_seconds"]) for r in ablation)
            cv_th = "<th>5 折 CV 准确率</th>" if has_cv else ""
            ablation_html = ("<h2>消融实验</h2><table><tr><th>配置</th><th>留出准确率</th><th>宏 F1</th>%s<th>词表维度</th><th>入模特征</th><th>训练耗时</th></tr>%s</table>" % (cv_th, ab_rows))
        cfg = result.config
        html_text = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title>
<style>
 body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;color:#1F2937;max-width:960px;margin:0 auto;padding:28px 32px;line-height:1.65;background:#F7F9FC}}
 h1{{color:#1F3A5F;font-size:26px;margin:0 0 4px;border-bottom:3px solid #2E75B6;padding-bottom:10px}}
 h2{{color:#1F3A5F;font-size:19px;margin:26px 0 10px;border-left:5px solid #2E75B6;padding-left:10px}}
 .meta{{color:#6B7A8A;font-size:13px;margin:6px 0 0}}
 table{{border-collapse:collapse;width:100%;margin:10px 0 6px;background:#fff;font-size:14px;box-shadow:0 1px 3px rgba(20,40,70,.08)}}
 th,td{{border:1px solid #C9D3DF;padding:8px 10px;text-align:center}}
 th{{background:#1F3A5F;color:#fff;font-weight:600}}
 tr:nth-child(even) td{{background:#F4F8FC}}
 tr.sum td{{font-weight:700;background:#E8F0F9}}
 .cards{{display:flex;gap:14px;flex-wrap:wrap;margin:14px 0 4px}}
 .card{{flex:1;min-width:150px;background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 4px rgba(20,40,70,.10);border-top:4px solid #2E75B6}}
 .card .k{{font-size:13px;color:#6B7A8A}} .card .v{{font-size:24px;font-weight:700;color:#1F3A5F;margin-top:2px}}
 .note{{color:#6B7A8A;font-size:13px}} .badge{{display:inline-block;background:#E8F0F9;color:#1F3A5F;border-radius:12px;padding:2px 10px;font-size:13px;margin-right:6px}}
 footer{{margin-top:28px;color:#6B7A8A;font-size:12px;border-top:1px solid #DDE3EA;padding-top:10px}}
</style></head><body>
<h1>{title}</h1>
<p class="meta">生成时间：{ts} ｜ 训练数据：reviews.csv（{total} 条）｜ 标签分布：{labels} ｜ 训练/测试：{tr}/{te}</p>
<div class="cards">
 <div class="card"><div class="k">测试集准确率</div><div class="v">{acc:.2%}</div></div>
 <div class="card"><div class="k">宏 F1</div><div class="v">{mf1:.4f}</div></div>
 <div class="card"><div class="k">词表维度</div><div class="v">{vocab}</div></div>
 <div class="card"><div class="k">入模特征</div><div class="v">{feat}</div></div>
</div>
<h2>模型配置</h2>
<p><span class="badge">多项式朴素贝叶斯 MultinomialNB</span><span class="badge">α = {alpha}</span><span class="badge">否定修饰 = {neg}</span><span class="badge">Bigram = {bi}</span><span class="badge">卡方选择 = {chi}</span></p>
<h2>分类指标（留出测试集）</h2>
<table><tr><th>类别</th><th>精确率</th><th>召回率</th><th>F1</th><th>样本数</th></tr>{rows}</table>
<p class="note">训练集准确率 {tr_acc:.4f}，与测试集准确率差值 {gap:.4f}，用于判断过拟合程度。</p>
<h2>混淆矩阵</h2>
<table><tr><th></th>{conf_head}</tr>{conf_rows}</table>
<h2>最具区分度的特征（log P(f|正面) − log P(f|负面)）</h2>
<table><tr><th>特征</th><th>权重</th></tr>{top_rows}</table>
{chi_block}
{cv_html}
{ablation_html}
<footer>SentimentAI 1.0 · 基于朴素贝叶斯的中文评论情感分析系统 · 本报告由 ResultExporter 自动生成</footer>
</body></html>""".format(
            title=e(title), ts=e(result.timestamp), total=result.data_summary.get("total", result.train_size + result.test_size),
            labels=e(str(result.label_counts)), tr=result.train_size, te=result.test_size,
            acc=m["accuracy"], mf1=m["macro"]["f1"], vocab=result.vocab_size, feat=result.feature_size,
            alpha=cfg.get("alpha", 1.0), neg="开" if cfg.get("use_negation") else "关",
            bi="开" if cfg.get("use_bigram") else "关",
            chi=("Top-%d" % cfg["select_k"]) if cfg.get("select_k") else "关",
            rows=rows, conf_head=conf_head, conf_rows=conf_rows, top_rows=top_rows,
            tr_acc=result.train_accuracy, gap=abs(result.train_accuracy - m["accuracy"]),
            chi_block=("<h2>卡方特征选择得分 TOP10</h2><table><tr><th>特征</th><th>卡方值</th></tr>%s</table>" % chi_rows) if chi_rows else "",
            cv_html=cv_html, ablation_html=ablation_html)
        path = self.path(filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(html_text)
        return path

    # ------------------------------------------------------------------ 文本报告
    def save_text_report(self, result: TrainingResult, filename: str = "evaluation_summary.txt",
                         cv: Optional[dict] = None, ablation: Optional[Sequence[dict]] = None) -> str:
        from .evaluator import report_text
        lines = []
        lines.append("=" * 72)
        lines.append("SentimentAI 评估摘要")
        lines.append("生成时间：%s" % result.timestamp)
        lines.append("模型配置：α=%.1f，否定修饰=%s，Bigram=%s，卡方选择=%s" % (
            result.config.get("alpha", 1.0), "开" if result.config.get("use_negation") else "关",
            "开" if result.config.get("use_bigram") else "关",
            ("Top-%d" % result.config["select_k"]) if result.config.get("select_k") else "关"))
        lines.append("数据：共 %s 条，标签分布 %s" % (result.data_summary.get("total", "-"), result.label_counts))
        lines.append("划分：训练集 %d 条，测试集 %d 条（分层留出）" % (result.train_size, result.test_size))
        lines.append("词表维度：%d，入模特征：%d，训练集准确率：%.4f" % (result.vocab_size, result.feature_size, result.train_accuracy))
        lines.append("-" * 72)
        lines.append("测试集分类指标：")
        lines.append(report_text(result.test_metrics))
        lines.append("-" * 72)
        lines.append("混淆矩阵（行=真实，列=预测）：")
        labs = result.confusion["labels"]
        lines.append("           " + "".join("%10s" % ("预测:" + l) for l in labs))
        for i, l in enumerate(labs):
            lines.append("%-10s " % ("真实:" + l) + "".join("%10d" % v for v in result.confusion["matrix"][i]))
        if cv:
            lines.append("-" * 72)
            lines.append("%d 折交叉验证：" % cv["k"])
            for f in cv["folds"]:
                lines.append("  第 %d 折：训练 %d，测试 %d，准确率 %.4f，宏 F1 %.4f" % (
                    f["fold"], f["train"], f["test"], f["accuracy"], f["macro_f1"]))
            lines.append("  平均：准确率 %.4f ± %.4f，宏 F1 %.4f ± %.4f" % (
                cv["accuracy_mean"], cv["accuracy_std"], cv["macro_f1_mean"], cv["macro_f1_std"]))
        if ablation:
            lines.append("-" * 72)
            lines.append("消融实验：")
            for r in ablation:
                lines.append("  %-28s 准确率=%.4f  宏F1=%.4f  词表=%d  入模特征=%d" % (
                    r["name"], r["accuracy"], r["macro_f1"], r["vocab_size"], r["feature_size"]))
        lines.append("=" * 72)
        path = self.path(filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return path

    # ------------------------------------------------------------------ 一键导出
    def export_all(self, result: TrainingResult, predictions: Sequence[Prediction],
                   cv: Optional[dict] = None, ablation: Optional[Sequence[dict]] = None) -> List[str]:
        files = [
            self.save_predictions_csv(predictions),
            self.save_report_html(result, cv=cv, ablation=ablation),
            self.save_text_report(result, cv=cv, ablation=ablation),
            self.save_metrics_png(result),
            self.save_confusion_png(result.confusion),
        ]
        if ablation:
            files.append(self.save_ablation_png(ablation))
        return files

    def list_exports(self) -> List[dict]:
        items = []
        for name in sorted(os.listdir(self.out_dir)):
            full = os.path.join(self.out_dir, name)
            if os.path.isfile(full):
                items.append({"name": name, "size": os.path.getsize(full), "path": full})
        return items
