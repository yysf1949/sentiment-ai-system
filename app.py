# -*- coding: utf-8 -*-
"""app.py —— SentimentAI 图形交互界面（Tkinter）

功能：
    ① 单条评论分析：输入评论 → 预测情感倾向（正面 / 负面）、置信度、概率分布、关键词贡献
    ② 批量评论分析：读取 data/test_reviews.txt → 逐条预测并以表格展示
    ③ 结果导出：预测 CSV、HTML 评估报告、指标柱状图与混淆矩阵 PNG

用法：
    python app.py                          # 启动界面（自动加载已训练模型）
    python app.py --demo --example 1       # 演示模式：自动批量分析并分析示例 1
    python app.py --demo --example 2       # 演示模式：自动批量分析并分析示例 2
"""
import argparse
import os
import tkinter as tk
from tkinter import messagebox, ttk

from sentiment_ai.analyzer import MODEL_PATH, POSITIVE_LABEL, DataAnalyzer
from sentiment_ai.exporter import ResultExporter
from sentiment_ai.tokenizer import NEGATION_WORDS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

TITLE = "SentimentAI · 中文评论情感分析系统 —— 《软件开发技术基础》终结性考试"
FONT_UI = "Microsoft YaHei UI"
FONT_DETAIL = "Microsoft YaHei UI"

BG = "#EEF2F8"
CARD = "#FFFFFF"
NAVY = "#1F3A5F"
BLUE = "#2E6BE6"
GREEN = "#1E8E5A"
GREEN_BG = "#E4F4EC"
RED = "#C0392B"
RED_BG = "#FBEAE8"
GRAY = "#6B7A8A"
LIGHT = "#F4F7FB"
BORDER = "#D8E0EA"
PURPLE = "#6B4FA8"

EXAMPLES = {
    1: "非常好用，已经推荐给朋友了！",
    2: "质量很差，太失望了，不推荐购买！",
    3: "外观很漂亮，但是做工有点粗糙，续航也不耐用，整体有点失望。",
}


class SentimentApp:
    def __init__(self, root: tk.Tk, demo_example: int = 0, demo_batch: bool = False):
        self.root = root
        self.exporter = ResultExporter(REPORTS_DIR)
        self.analyzer = self._load_or_train()
        self.preds = []
        self.iid_to_index = {}
        self.demo_example = demo_example
        self.demo_batch = demo_batch

        root.title(TITLE)
        root.geometry("1500x900+24+20")
        root.configure(bg=BG)
        root.minsize(1320, 820)
        root.protocol("WM_DELETE_WINDOW", root.destroy)

        self._build_header()
        self._build_body()
        self._build_status()
        self._refresh_model_badge()
        self._chat_placeholder()
        if demo_example or demo_batch:
            root.after(700, self._run_demo)

    # ------------------------------------------------------------------ 模型
    def _load_or_train(self) -> DataAnalyzer:
        if os.path.exists(MODEL_PATH):
            try:
                return DataAnalyzer.load(MODEL_PATH)
            except Exception:
                pass
        analyzer = DataAnalyzer.create_default()
        analyzer.train(save_model_path=MODEL_PATH)
        return analyzer

    def _card(self, parent, **kw) -> tk.Frame:
        return tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1, **kw)

    # ------------------------------------------------------------------ 顶部
    def _build_header(self):
        bar = tk.Frame(self.root, bg=NAVY, height=76)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        left = tk.Frame(bar, bg=NAVY)
        left.pack(side="left", padx=22, pady=10)
        tk.Label(left, text="SentimentAI · 中文评论情感分析系统", bg=NAVY, fg="#FFFFFF",
                 font=(FONT_UI, 17, "bold")).pack(anchor="w")
        tk.Label(left, text="基于自实现多项式朴素贝叶斯 ｜ 否定修饰特征 + 卡方特征选择 ｜ 情感分析应用系统",
                 bg=NAVY, fg="#C5D3E8", font=(FONT_UI, 9)).pack(anchor="w", pady=(2, 0))
        self.badge = tk.Label(bar, text="", bg="#2B4C78", fg="#E8F0FB", font=(FONT_UI, 9),
                              padx=14, pady=7, justify="left")
        self.badge.pack(side="right", padx=22)

    def _refresh_model_badge(self):
        card = self.analyzer.model_card()
        if card.get("trained"):
            self.badge.config(text="模型：多项式朴素贝叶斯 ｜ 入模特征 %d 维 ｜ 测试集准确率 %.2f%% ｜ 宏 F1 %.4f" % (
                card["feature_size"], card["test_accuracy"] * 100, card["macro_f1"]))
        else:
            self.badge.config(text="模型未加载")

    # ------------------------------------------------------------------ 主体
    def _build_body(self):
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=18, pady=(14, 6))
        body.columnconfigure(0, weight=0, minsize=548)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        self._build_left(body)
        self._build_right(body)

    def _build_left(self, parent):
        left = tk.Frame(parent, bg=BG, width=548)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left.grid_propagate(False)

        # ---------------- 单条分析卡片
        card = self._card(left)
        card.pack(fill="x")
        head = tk.Frame(card, bg=CARD)
        head.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(head, text="① 单条评论情感分析", bg=CARD, fg=NAVY, font=(FONT_UI, 11, "bold")).pack(side="left")
        tk.Label(head, text="输入一句评论，查看情感倾向与关键词贡献", bg=CARD, fg=GRAY,
                 font=(FONT_UI, 9)).pack(side="right")

        self.entry = tk.Text(card, height=4, font=(FONT_UI, 12), bg="#FBFCFE", fg="#1F2937",
                             relief="solid", bd=1, wrap="word", highlightthickness=1,
                             highlightbackground=BORDER, highlightcolor=BLUE, insertbackground=NAVY)
        self.entry.pack(fill="x", padx=16, pady=(4, 6))
        self.entry.bind("<Control-Return>", lambda e: self._analyze())

        btns = tk.Frame(card, bg=CARD)
        btns.pack(fill="x", padx=16, pady=(0, 6))
        for idx, (label, text) in enumerate([("示例1 正面", EXAMPLES[1]), ("示例2 负面", EXAMPLES[2]), ("示例3 转折", EXAMPLES[3])]):
            b = tk.Button(btns, text=label, font=(FONT_UI, 9), bg=LIGHT, fg=NAVY, relief="flat",
                          activebackground="#E3ECF9", cursor="hand2", padx=8, pady=2,
                          command=lambda t=text: self._fill_example(t))
            b.pack(side="left", padx=(0, 6))
        tk.Button(btns, text="清  空", font=(FONT_UI, 9), bg=LIGHT, fg=GRAY, relief="flat",
                  activebackground="#E3ECF9", cursor="hand2", padx=8, pady=2,
                  command=self._clear_entry).pack(side="left")
        tk.Button(btns, text="开始分析", font=(FONT_UI, 10, "bold"), bg=BLUE, fg="#FFFFFF", relief="flat",
                  activebackground="#1F58C9", activeforeground="#FFFFFF", cursor="hand2", padx=18, pady=4,
                  command=self._analyze).pack(side="right")

        # ---------------- 结果卡片
        res = self._card(left)
        res.pack(fill="both", expand=True, pady=(10, 0))
        rhead = tk.Frame(res, bg=CARD)
        rhead.pack(fill="x", padx=16, pady=(10, 2))
        tk.Label(rhead, text="分析结果", bg=CARD, fg=NAVY, font=(FONT_UI, 11, "bold")).pack(side="left")
        self.result_badge = tk.Label(rhead, text="", bg=CARD, fg=GRAY, font=(FONT_UI, 10, "bold"))
        self.result_badge.pack(side="left", padx=(10, 0))

        prob_wrap = tk.Frame(res, bg=CARD)
        prob_wrap.pack(fill="x", padx=16, pady=(6, 2))
        self.bar_labels = {}
        self.bar_canvases = {}
        for cls in ["正面", "负面"]:
            row = tk.Frame(prob_wrap, bg=CARD)
            row.pack(fill="x", pady=3)
            tk.Label(row, text="%s概率" % cls, bg=CARD, fg=GRAY, font=(FONT_UI, 9), width=8, anchor="w").pack(side="left")
            cv = tk.Canvas(row, width=300, height=16, bg="#E9EEF5", highlightthickness=0)
            cv.pack(side="left", padx=(4, 8))
            lb = tk.Label(row, text="—", bg=CARD, fg=NAVY, font=(FONT_UI, 9, "bold"), width=9, anchor="w")
            lb.pack(side="left")
            self.bar_canvases[cls] = cv
            self.bar_labels[cls] = lb

        tk.Label(res, text="关键词贡献（数值为对“正面 vs 负面”对数几率的贡献，正=支持正面）", bg=CARD, fg=GRAY,
                 font=(FONT_UI, 9)).pack(anchor="w", padx=16, pady=(8, 2))
        self.detail = tk.Text(res, height=8, font=(FONT_DETAIL, 10), bg="#FBFCFE", fg="#1F2937",
                              relief="solid", bd=1, wrap="word", state="disabled",
                              highlightthickness=1, highlightbackground=BORDER)
        self.detail.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        self.detail.tag_configure("pos", foreground=GREEN, font=(FONT_DETAIL, 10, "bold"))
        self.detail.tag_configure("neg", foreground=RED, font=(FONT_DETAIL, 10, "bold"))
        self.detail.tag_configure("dim", foreground=GRAY, font=(FONT_UI, 9))
        self.detail.tag_configure("head", foreground=NAVY, font=(FONT_UI, 10, "bold"))

    def _build_right(self, parent):
        right = self._card(parent)
        right.grid(row=0, column=1, sticky="nsew")
        head = tk.Frame(right, bg=CARD)
        head.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(head, text="② 批量评论分析", bg=CARD, fg=NAVY, font=(FONT_UI, 11, "bold")).pack(side="left")
        tk.Label(head, text="数据来源：data/test_reviews.txt（24 条待预测评论）", bg=CARD, fg=GRAY,
                 font=(FONT_UI, 9)).pack(side="left", padx=(10, 0))

        bar = tk.Frame(right, bg=CARD)
        bar.pack(fill="x", padx=16, pady=(2, 8))
        tk.Button(bar, text="▶  批量分析", font=(FONT_UI, 10, "bold"), bg=BLUE, fg="#FFFFFF", relief="flat",
                  activebackground="#1F58C9", activeforeground="#FFFFFF", cursor="hand2", padx=16, pady=4,
                  command=self._batch_analyze).pack(side="left")
        tk.Button(bar, text="导出全部结果", font=(FONT_UI, 9), bg=LIGHT, fg=NAVY, relief="flat",
                  activebackground="#E3ECF9", cursor="hand2", padx=12, pady=4,
                  command=self._export_all).pack(side="left", padx=(8, 0))
        tk.Button(bar, text="打开结果目录", font=(FONT_UI, 9), bg=LIGHT, fg=NAVY, relief="flat",
                  activebackground="#E3ECF9", cursor="hand2", padx=12, pady=4,
                  command=self._open_reports).pack(side="left", padx=(8, 0))
        self.batch_info = tk.Label(bar, text="尚未批量分析", bg=CARD, fg=GRAY, font=(FONT_UI, 9))
        self.batch_info.pack(side="right")

        wrap = tk.Frame(right, bg=CARD)
        wrap.pack(fill="both", expand=True, padx=16, pady=(0, 6))
        style = ttk.Style()
        style.configure("Batch.Treeview", font=(FONT_UI, 10), rowheight=27, background=CARD,
                        fieldbackground=CARD, foreground="#1F2937")
        style.configure("Batch.Treeview.Heading", font=(FONT_UI, 10, "bold"), background="#E8EEF6", foreground=NAVY)
        style.map("Batch.Treeview", background=[("selected", "#D6E4F7")], foreground=[("selected", NAVY)])
        cols = ("idx", "text", "label", "conf")
        self.tree = ttk.Treeview(wrap, columns=cols, show="headings", style="Batch.Treeview", selectmode="browse")
        for c, text, width, anchor in [("idx", "序号", 52, "center"), ("text", "评论文本", 420, "w"),
                                       ("label", "预测", 64, "center"), ("conf", "置信度", 82, "center")]:
            self.tree.heading(c, text=text)
            self.tree.column(c, width=width, anchor=anchor, stretch=(c == "text"))
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.tag_configure("pos", foreground=GREEN)
        self.tree.tag_configure("neg", foreground=RED)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        self.row_detail = tk.Label(right, text="提示：点击表格中任意一行可查看该评论的关键词贡献。", bg="#F7FAFD",
                                   fg=GRAY, font=(FONT_UI, 9), anchor="w", justify="left", padx=12, pady=6,
                                   wraplength=760)
        self.row_detail.pack(fill="x", padx=16, pady=(0, 12))

    def _build_status(self):
        bar = tk.Frame(self.root, bg="#E3EAF4", height=30)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        self.status = tk.Label(bar, text="就绪", bg="#E3EAF4", fg=NAVY, font=(FONT_UI, 9), anchor="w")
        self.status.pack(side="left", padx=16)
        tk.Label(bar, text="2680201200830 礼擎 · 终结性考试", bg="#E3EAF4", fg=GRAY,
                 font=(FONT_UI, 9)).pack(side="right", padx=16)

    # ------------------------------------------------------------------ 交互逻辑
    def _chat_placeholder(self):
        self._set_detail([("等待分析…\n\n", "dim"),
                          ("在左侧输入一条评论并点击“开始分析”，或点击“批量分析”处理测试文本。\n", "dim"),
                          ("示例：\n", "dim"),
                          ("  · 非常好用，已经推荐给朋友了！\n", "dim"),
                          ("  · 质量很差，太失望了，不推荐购买！\n", "dim")])

    def _set_detail(self, parts):
        self.detail.config(state="normal")
        self.detail.delete("1.0", "end")
        for text, tag in parts:
            self.detail.insert("end", text, tag)
        self.detail.config(state="disabled")

    def _fill_example(self, text):
        self.entry.delete("1.0", "end")
        self.entry.insert("1.0", text)
        self.status.config(text="已填入示例评论，点击“开始分析”查看结果")

    def _clear_entry(self):
        self.entry.delete("1.0", "end")
        self._chat_placeholder()
        self.result_badge.config(text="", bg=CARD)
        for cls, cv in self.bar_canvases.items():
            cv.delete("all")
            self.bar_labels[cls].config(text="—")
        self.status.config(text="已清空输入")

    def _analyze(self):
        text = self.entry.get("1.0", "end").strip()
        if not text:
            messagebox.showinfo("提示", "请先输入一条评论")
            return
        p = self.analyzer.predict(text)
        color = GREEN if p.label == POSITIVE_LABEL else RED
        bg = GREEN_BG if p.label == POSITIVE_LABEL else RED_BG
        self.result_badge.config(text="● %s（置信度 %.2f%%）" % (p.label, p.confidence * 100), bg=bg, fg=color)
        for cls, cv in self.bar_canvases.items():
            prob = p.proba.get(cls, 0.0)
            cv.delete("all")
            width = max(2, int(300 * prob))
            cv.create_rectangle(0, 0, width, 16, fill=(GREEN if cls == "正面" else RED), width=0)
            self.bar_labels[cls].config(text="%.2f%%" % (prob * 100),
                                        fg=(GREEN if cls == "正面" else RED))
        parts = [("评论文本  ", "head"), (text + "\n", None),
                 ("分词结果  ", "head"), ("%s（%d 个词）\n" % (" / ".join(p.tokens), len(p.tokens)), None),
                 ("特征向量  ", "head"), ("%s\n" % ("，".join("%s=%d" % (k, v) for k, v in sorted(p.features.items())) or "（无有效特征）"), None),
                 ("预测结论  ", "head"), ("%s" % p.label, ("pos" if p.label == POSITIVE_LABEL else "neg")),
                 ("    置信度 %.4f    正面概率 %.4f    负面概率 %.4f\n" % (
                     p.confidence, p.proba.get("正面", 0), p.proba.get("负面", 0)), None),
                 ("\n关键词贡献（正=支持正面，负=支持负面）：\n", "head")]
        if p.contributors:
            for feat, w in p.contributors:
                tag = "pos" if w > 0 else "neg"
                parts.append(("  %-12s %+8.4f  %s\n" % (feat, w, "→ 支持正面" if w > 0 else "→ 支持负面"), tag))
        else:
            parts.append(("  （未命中任何入模特征，模型仅依据先验概率给出判断）\n", "dim"))
        self._set_detail(parts)
        self.status.config(text="分析完成：%s（置信度 %.2f%%）｜ 文本 %d 字 → %d 个词 → %d 个特征" % (
            p.label, p.confidence * 100, len(text), len(p.tokens), len(p.features)))

    def _batch_analyze(self):
        try:
            preds = self.analyzer.predict_file()
        except Exception as e:  # 数据文件缺失等
            messagebox.showerror("批量分析失败", str(e))
            return
        self.preds = preds
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self.iid_to_index = {}
        for i, p in enumerate(preds, 1):
            iid = self.tree.insert("", "end", values=(i, p.text, p.label, "%.2f%%" % (p.confidence * 100)),
                                   tags=("pos" if p.label == POSITIVE_LABEL else "neg",))
            self.iid_to_index[iid] = i - 1
        n_pos = sum(1 for p in preds if p.label == POSITIVE_LABEL)
        self.batch_info.config(text="共 %d 条 ｜ 正面 %d 条 ｜ 负面 %d 条" % (len(preds), n_pos, len(preds) - n_pos))
        self.status.config(text="批量分析完成：%d 条评论，正面 %d 条，负面 %d 条" % (len(preds), n_pos, len(preds) - n_pos))
        if preds:
            first = self.tree.get_children()[0]
            self.tree.selection_set(first)
            self.tree.see(first)

    def _on_tree_select(self, _event=None):
        sel = self.tree.selection()
        if not sel or not self.preds:
            return
        p = self.preds[self.iid_to_index[sel[0]]]
        top = "，".join("%s(%+.2f)" % (f, w) for f, w in p.contributors[:3]) or "无"
        self.row_detail.config(text="第 %d 条：%s ｜ 预测 %s（置信度 %.2f%%）｜ 关键词贡献：%s" % (
            self.iid_to_index[sel[0]] + 1, p.text, p.label, p.confidence * 100, top))

    def _export_all(self):
        if not self.preds:
            self._batch_analyze()
            if not self.preds:
                return
        try:
            files = [self.exporter.save_predictions_csv(self.preds),
                     self.exporter.save_report_html(self.analyzer.result),
                     self.exporter.save_text_report(self.analyzer.result),
                     self.exporter.save_metrics_png(self.analyzer.result),
                     self.exporter.save_confusion_png(self.analyzer.result.confusion)]
        except Exception as e:
            messagebox.showerror("导出失败", str(e))
            return
        self.status.config(text="已导出 %d 个结果文件到 reports/ 目录" % len(files))
        messagebox.showinfo("导出完成", "已导出以下文件到 reports/ 目录：\n\n" +
                            "\n".join(os.path.basename(f) for f in files))

    def _open_reports(self):
        os.makedirs(REPORTS_DIR, exist_ok=True)
        os.startfile(REPORTS_DIR)

    # ------------------------------------------------------------------ 演示模式
    def _run_demo(self):
        if self.demo_batch:
            self._batch_analyze()
        if self.demo_example:
            self._fill_example(EXAMPLES[self.demo_example])
            self._analyze()


def main():
    parser = argparse.ArgumentParser(description="SentimentAI 图形界面")
    parser.add_argument("--demo", action="store_true", help="演示模式：自动执行批量分析与示例分析")
    parser.add_argument("--example", type=int, choices=[1, 2, 3], default=0, help="演示模式下自动分析的示例编号")
    args = parser.parse_args()
    root = tk.Tk()
    SentimentApp(root, demo_example=(args.example if args.demo else 0), demo_batch=args.demo)
    root.mainloop()


if __name__ == "__main__":
    main()
