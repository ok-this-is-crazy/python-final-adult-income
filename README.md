# 成人收入层级的探索与可解释预测

本项目是《基于 Python 的问题解析》课程期末大作业的可复现实现：使用公开的 **UCI Adult（Census Income）** 数据，完成数据清洗、探索性分析、类别不平衡下的机器学习建模、交叉验证调参、独立测试评价与分组误差审计。

**公开仓库**：<https://github.com/ok-this-is-crazy/python-final-adult-income>

- **研究问题**：哪些可观测特征与“年收入 >50K”相关？线性模型与树集成模型谁更适合识别少数的高收入群体？模型的预测信号与误差在不同群体间是否一致？
- **技术栈**：Python 3.14、NumPy、pandas、scikit-learn、Matplotlib、Jupyter。
- **可复现性**：固定随机种子 2026；原始数据保存在仓库内并校验 SHA-256；一条命令重跑全部分析，9 个单元测试覆盖关键数据/模型行为。

> 本项目仅用于课程学习与历史数据分析。数据来自 1994 年美国人口普查，模型结果不代表因果关系，也不得用于招聘、信贷、社会福利等真实决策。

## 主要结果

严格按训练集 60% / 验证集 20% / 测试集 20% 分层划分；所有预处理仅在训练折拟合；在训练集上以 5 折交叉验证的 PR-AUC 调参，在验证集选择正类 F1 最优阈值，最后只在测试集（9,758 条）评价一次。

| 模型 | 验证集选择阈值 | 测试 PR-AUC | 测试 ROC-AUC | 测试 F1 | 精确率 | 召回率 | 平衡准确率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 多数类基线 | 0.500 | 0.239 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.641 | 0.770 | 0.909 | 0.698 | 0.659 | 0.741 | 0.810 |
| Random Forest | 0.644 | 0.814 | 0.922 | 0.712 | 0.697 | 0.727 | 0.814 |
| HistGradientBoosting（HGB） | 0.656 | **0.832** | **0.930** | **0.733** | 0.695 | **0.776** | **0.834** |

HGB 在交叉验证与测试集上的 PR-AUC 均最高（CV PR-AUC = 0.8253 ± 0.0064）。测试集上 2,336 名真实高收入者中，HGB 正确识别 1,812 人、漏判 524 人；同时产生 797 个假阳性。资本收益、婚姻状态、教育年限、年龄、资本损失与职业是排列重要性最高的特征。

> 结果解读请以报告为准：capital-gain 和 capital-loss 与收入构成高度相关，保留它们会抬高预测指标；分组审计也显示模型对女性、Black 等组的高收入样本召回率较低。详细局限见报告。

## 数据来源

- 数据集：**Adult**（又称 Census Income），UCI Machine Learning Repository，1996。
- 来源页面：<https://archive.ics.uci.edu/dataset/2/adult>
- 官方下载：<https://archive.ics.uci.edu/static/public/2/adult.zip>
- DOI：<https://doi.org/10.24432/C5XW20>
- 建议引用：Becker, B., & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
- 获取日期：2026-12-28。

仓库保留原始文件与归档，方便离线复现：

| 文件 | 说明 | SHA-256 |
|---|---|---|
| data/raw/adult.zip | 官方压缩包 | 7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb |
| data/raw/adult.data | 官方训练部分，32,561 条 | 5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d |
| data/raw/adult.test | 官方测试部分，16,281 条 | a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05 |
| data/raw/adult.names | 变量说明 | c248284c0b5de30c9e1958d6cdd168a34a654758b620e68f46aefa83fc0a576a |
| data/processed/adult_clean.csv | 清洗、去重后的分析数据，48,790 条 | 由脚本生成 |

### 清洗规则

1. 显式指定 15 个原始字段名；测试文件首行是说明行，自动跳过。
2. 去除首尾空格，把“?”和空字符串视为缺失；测试标签末尾句点去除后统一映射：“<=50K” → 0，“>50K” → 1。
3. 数值列做可转换性和取值范围校验；分类缺失保留为显式类别 Unknown，不删除样本。
4. 合并官方两个文件后，在划分之前按“全部原始特征 + 标准化标签”精确去重，移除 52 条重复记录，剩余 48,790 条（负类 37,109，正类 11,681，正类占 23.94%）。
5. 固定种子 2026 做分层划分：训练集 29,274、验证集 9,758、测试集 9,758；索引互斥。

## 目录结构

~~~text
.
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                         # 官方原始数据与校验值已在 README 记录
│   └── processed/adult_clean.csv    # 清洗后的可复现数据
├── src/income_analysis/
│   ├── exceptions.py               # 自定义异常体系
│   ├── config.py                   # 路径、字段、随机种子、SHA-256
│   ├── data.py                     # AdultIncomeData 类：核对、读取、清洗、划分
│   ├── eda.py                      # 分组统计与 EDA 图
│   ├── modeling.py                 # Pipeline、调参、阈值、评价、解释、分组审计
│   └── utils.py                    # JSON 序列化
├── scripts/run_all.py              # 一键复现入口
├── notebooks/analysis.ipynb         # 已执行的分析叙事 notebook
├── results/                         # 指标、调参明细、系数、重要性、预测、分组结果
├── figures/                         # 报告所用全部图
├── tests/test_core.py               # 9 个 unittest 用例
└── report/build_report.py           # 报告 DOCX 生成脚本（不含含学号的 PDF）
~~~

## 运行环境

在 **macOS arm64 / Python 3.14.6** 上测试通过（2026-12-28）。依赖精确版本见 requirements.txt：

- numpy 2.4.6、pandas 3.0.3、scipy 1.18.0
- scikit-learn 1.9.0、joblib 1.5.3、matplotlib 3.11.0
- nbformat 5.10.4、nbconvert 7.17.1、ipykernel 6.31.0、python-docx 1.2.0

建议新建虚拟环境，避免影响系统 Python：

~~~bash
cd python-final-adult-income
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

如其他平台的 Python 版本导致旧版本依赖无法安装，可使用相近版本的包；本仓库报告中的数字对应上表版本与种子 2026。

## 复现步骤

### 1. 一键运行全部分析

~~~bash
python scripts/run_all.py --n-jobs -1
~~~

脚本依次完成：校验原始数据 SHA-256 → 清洗并写出 data/processed/adult_clean.csv → EDA 统计与制图 → 五折交叉验证调参（4+12+16 个候选，共 160 次拟合）→ 验证集选阈值 → 测试集评价 → 系数、排列重要性与分组审计。本机全部运行约 100 秒，实际时间取决于 CPU 核数、内存和 BLAS 实现。没有网络时也可直接运行，因为原始数据已随仓库提供。

如果删除了 data/raw 且希望重新从 UCI 获取数据：

~~~bash
python scripts/run_all.py --download --n-jobs -1
~~~

下载后仍会校验 SHA-256；网络失败、归档损坏或校验不一致都会抛出 DataSourceError 并返回非零退出码。

### 2. 运行单元测试

~~~bash
python -m unittest discover -s tests -v
~~~

测试不依赖已训练的模型文件，直接读取仓库原始数据与内存小样本，覆盖：

- 标签末尾句点规范化、未知/缺失标签；
- 非法数值文本、越界年龄、缺失原始目录；
- 真实数据样本质量及三份数据索引互斥；
- 阈值/混淆矩阵/平衡指标基础行为，零召回基线的指标；
- 逻辑回归 Pipeline 对未见国家类别的稳健编码。

### 3. 重新执行 notebook

~~~bash
jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --inplace --ExecutePreprocessor.timeout=120
~~~

也可以先在仓库根目录启动 jupyter lab notebooks/analysis.ipynb。notebook 调用收入包并读取已生成的 results 与 figures；请先完成步骤 1。它会用非法收入标签的小型内存示例演示 DataSchemaError 的捕获。

### 4. 重新生成报告（可选）

~~~bash
python report/build_report.py                       # 生成待补链接预览版 DOCX
python report/build_report.py --github-url https://github.com/<user>/<repo>
~~~

生成后得到 report/report.docx，用 Microsoft Word / LibreOffice 导出 PDF。报告最终提交版不纳入公开 Git 仓库，以避免额外公开学号个人信息。

## 方法摘要

- **特征**：age、education-num、capital-gain、capital-loss、hours-per-week 为数值列；workclass、marital-status、occupation、relationship、race、sex、native-country 为分类列。不把抽样权重 fnlwgt 入模；education 文本仅用于 EDA，避免与 education-num 完全重复。
- **防泄漏管道**：数值列中位数填补（逻辑回归再加 StandardScaler）；分类列众数填补并 OneHotEncoder(drop="first", handle_unknown="ignore")；全部步骤和估计器组成 sklearn Pipeline，交叉验证中只在训练折拟合。
- **Logistic Regression**：class_weight=balanced，liblinear，L2，max_iter=3000；C ∈ {0.01, 0.1, 1, 10}。
- **Random Forest**：300 棵树，class_weight=balanced_subsample；max_depth ∈ {None, 16}、min_samples_leaf ∈ {1, 5, 10}、max_features ∈ {sqrt, 0.3}。
- **HistGradientBoosting**：class_weight=balanced，early_stopping=False；learning_rate ∈ {0.05, 0.1}、max_iter ∈ {200, 400}、max_leaf_nodes ∈ {15, 31}、l2_regularization ∈ {0, 1}。
- **选择准则**：5 折分层交叉验证的平均 PR-AUC；验证集上使正类 F1 最大的阈值；测试集只评价一次。完整调参过程在各 tuning_*.csv 与 tuning_summary.csv。
- **解释**：逻辑回归标准化系数及优势比；最佳树模型的测试集排列重要性（8 次重复，scoring=average_precision）；按性别与种族计算召回率、假阳性率、精确率。排列重要性用于描述模型，不作因果推断。

## 输出文件

| 路径 | 内容 |
|---|---|
| results/analysis_summary.json | 一次运行的完整汇总（来源、数据质量、EDA、模型、耗时） |
| results/model_results.json | 各模型最佳参数、CV 均值/标准差、阈值、测试指标、混淆矩阵 |
| results/tuning_summary.csv | 各模型搜索空间大小、最终参数与耗时 |
| results/tuning_logistic_regression.csv 等 | 每个候选参数的每一折平均 PR-AUC 与标准差、排名 |
| results/model_comparison.csv | 测试集指标对比表 |
| results/logistic_coefficients.csv | 特征、系数、优势比、可读名称 |
| results/permutation_importance.csv | HGB 各特征的排列重要性均值与标准差 |
| results/subgroup_metrics.csv | HGB 在性别/种族各组上的样本量、召回率、假阳性率、精确率 |
| results/test_predictions.csv | 测试集各模型概率与预测、真实标签、性别/种族等分组字段 |
| results/eda_*.csv、eda_summary.json | EDA 分组统计与相关系数 |
| figures/*.png | 报告用 EDA、ROC/PR、混淆矩阵、系数、排列重要性图 |

## 主要局限

1. **时代与外推**：1994 年美国人口普查特定样本，50K 门槛未按通胀调整，不能外推到今天或其他国家。
2. **近义信息**：capital-gain/capital-loss 与收入构成高度相关，保留它们使任务更接近“利用完整税务相关记录分类”，性能不应被解读为仅凭背景特征预测收入的能力。后续应做剔除这两个变量的消融实验。
3. **观察数据**：仅能说明预测关联，不能给出教育、婚姻等的因果效应；类别之间相关且可能携带历史偏差。
4. **实验范围**：单一随机种子/一次划分，未做重复交叉验证、概率校准、配对显著性检验和外部时间验证；调参网格较克制；分组样本较小，未给出置信区间。
5. **公平性**：总体高 PR-AUC 不等于各组同样有效；模型不应直接用于高风险决策。

## 数据归档与引用

若需引用原始数据集，请引用：

> Becker, B., & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

仓库中的分析与文档代码为完成课程作业而编写；原始数据版权与引用归 UCI / 原作者所有。
