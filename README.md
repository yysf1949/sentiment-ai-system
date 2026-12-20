# SentimentAI · 基于朴素贝叶斯的中文评论情感分析系统

《软件开发技术基础》终结性考试大作业：一个完整的、纯 Python 实现的 AI 应用系统，覆盖 **数据输入 → 核心算法 → 结果展示 → 模型与结果导出** 全流程，采用面向对象架构（`DataReader` / `DataAnalyzer` / `ResultExporter` 等），不依赖任何机器学习框架。

- 作者：周礼攀（学号 2680201200830）
- 仓库地址：<https://github.com/yysf1949/sentiment-ai-system>
- 运行环境：Windows 11 / Python 3.14（仅标准库 + Pillow 用于图表绘制与测试校验）

## 1. 功能特性

| 模块 | 说明 |
| --- | --- |
| 数据输入 `DataReader` | 读取带标注语料 `data/reviews.csv`（UTF-8-SIG / UTF-8 / GBK 自适应）与待预测文本 `data/test_reviews.txt`，完成校验与统计描述 |
| 中文分词 `Tokenizer` | 基于领域词典（`data/dict.txt`）的**正向最大匹配（FMM）**分词，过滤停用词，保留否定词与程度副词 |
| 特征工程 `FeatureExtractor` | 一阶词袋、Bigram 搭配、**否定修饰特征（NOT_词，替换式）**、**卡方（Chi-Square）特征选择** |
| 分类器 `MultinomialNB` | 自实现多项式朴素贝叶斯：拉普拉斯平滑、对数域计算、概率输出、最具区分度特征分析 |
| 评估 `evaluator` | 混淆矩阵、精确率 / 召回率 / F1、宏平均 / 加权平均、分层留出划分、分层 K 折交叉验证 |
| 分析器 `DataAnalyzer` | 训练、留出评估、单条/批量预测、**关键词贡献度**解释、交叉验证、消融实验、模型 JSON 持久化 |
| 导出 `ResultExporter` | 预测结果 CSV、自包含 HTML 评估报告、文本摘要、指标柱状图、混淆矩阵热力图、消融对比图（PIL 绘制） |
| 图形界面 `app.py` | Tkinter 桌面界面：单条分析（概率条 + 关键词贡献）、批量分析表格、一键导出结果 |

## 2. 目录结构

```
exam/
├── app.py                      # Tkinter 图形界面
├── run_console.py              # 命令行演示（9 个部分，用于截图与自验）
├── sentiment_ai/               # 核心包
│   ├── reader.py               #   DataReader   数据读取与校验
│   ├── tokenizer.py            #   Tokenizer    正向最大匹配分词
│   ├── feature.py              #   FeatureExtractor 特征工程 + 卡方选择
│   ├── naive_bayes.py          #   MultinomialNB 多项式朴素贝叶斯
│   ├── evaluator.py            #   评估指标与数据划分
│   ├── analyzer.py             #   DataAnalyzer 流水线编排
│   └── exporter.py             #   ResultExporter 结果导出
├── tests/                      # 单元测试（108 个用例）
│   ├── test_reader.py          # 14 个
│   ├── test_tokenizer.py       # 14 个
│   ├── test_feature.py         # 19 个
│   ├── test_evaluator.py       # 16 个
│   ├── test_naive_bayes.py     # 15 个
│   ├── test_analyzer.py        # 19 个
│   └── test_exporter.py        # 11 个
├── data/
│   ├── reviews.csv             # 1000 条标注评论（正面 500 / 负面 500）
│   ├── test_reviews.txt        # 24 条待预测评论
│   ├── dict.txt                # 领域词典（267 个词）
│   └── stopwords.txt           # 停用词表（80 个）
├── models/sentiment_nb.json    # 已训练模型（JSON 持久化）
├── reports/                    # 导出结果（预测 CSV、HTML 报告、PNG 图表）
└── docs/                       # 用户手册、系统设计与测试说明
```

## 3. 快速开始

```bash
# 1) 启动图形界面（自动加载 models/sentiment_nb.json，缺失时自动训练并保存）
python app.py

# 2) 命令行演示
python run_console.py --part 1   # 环境信息与项目结构
python run_console.py --part 2   # 数据总览
python run_console.py --part 3   # 模型训练与留出评估
python run_console.py --part 4   # 消融实验
python run_console.py --part 5   # 5 折交叉验证
python run_console.py --part 6   # 单条 / 批量预测并导出 results

# 3) 运行全部单元测试
python -m unittest discover -s tests
```

## 4. 模型与算法

**默认模型配置**：多项式朴素贝叶斯（α = 1.0，Laplace 平滑），特征 = 词袋 + 否定修饰特征（不启用 Bigram 与卡方选择）。

```
训练流程：
  读取 reviews.csv → 分层留出划分（8:2，seed=42）
  → 分词（FMM + 停用词）→ 构建词表 → 否定修饰特征（不/不太/并不/不怎么/毫不/没有 + 评价词 → NOT_评价词）
  → MultinomialNB.fit（对数先验 + 对数条件概率）
  → 测试集预测 → 混淆矩阵 / P-R-F1 → 保存模型 JSON

预测流程：
  输入文本 → 分词 → 特征向量（仅保留入模特征）→ 对数联合概率 → 概率归一化（Softmax）
  → 输出标签、置信度、关键词贡献（count × (logP(f|正面) − logP(f|负面))）
```

**核心指标（测试集 200 条）**：准确率 97.50%，宏 F1 0.9750；**5 折交叉验证**：准确率 96.70% ± 1.48%。

**消融实验**（同一数据划分，5 折 CV 准确率）：

| 配置 | 留出准确率 | 5 折 CV 准确率 | 词表维度 | 入模特征 |
| --- | --- | --- | --- | --- |
| A 基线：Unigram 词袋 | 0.9750 | 0.9590 ± 0.0204 | 187 | 187 |
| B 基线 + Bigram | 0.9600 | 0.9360 ± 0.0198 | 2852 | 2852 |
| **C 否定修饰特征（最终模型）** | **0.9750** | **0.9670 ± 0.0148** | 232 | 232 |
| D 否定修饰 + Bigram | 0.9550 | 0.9520 ± 0.0160 | 2897 | 2897 |
| E 否定修饰 + 卡方 Top-150 | 0.9650 | 0.9620 ± 0.0175 | 232 | 150 |

结论：否定修饰特征是主要增益来源（CV +0.80 个百分点）；Bigram 在小语料上导致维度膨胀、泛化下降；卡方 Top-150 可将维度压缩 35.3%，作为可选降维开关保留。

## 5. 版本管理

项目使用 Git 管理，提交历史覆盖“初始化 → 数据读取 → 分词 → 特征 → 模型与评估 → 分析与导出 → 界面与命令行 → 单元测试 → 文档”，完整记录见 `git log`。

## 6. 文档

- `docs/用户手册.md`：安装、界面与命令行使用、输出文件说明、常见问题
- `docs/系统设计与测试说明.md`：需求分析、总体设计、详细设计、测试分析摘要
- 终结性考试提交包内的实验报告：完整的需求分析、总体设计、详细设计、测试分析报告、用户手册、运行实例、用户反馈与更新计划
