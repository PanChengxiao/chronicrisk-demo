# 慢病风险预测系统 · 逻辑架构说明

> 定位：一个**单机可跑、可解释、可对比**的小模型系统。输入一次体检/病历指标，输出心脏病与糖尿病两种风险概率，并说明"为什么是这个分数"。不追求线上高并发，追求**结构清楚、结论可复现**。

![逻辑架构](figs/architecture.png)

---

## 1. 一句话架构

**五个层次、两条病种链路、一个横切面。**

- 纵向五层：数据层 → 特征层 → 模型层 → 推理层 → 应用层，数据只向上流，依赖只向下指。
- 横向两链路：心脏病、糖尿病各走一条 `数据适配 → 特征 → ModelBundle`，在推理层汇合，在应用层并排展示。
- 一个横切面：评估与可解释、实验与产物管理，服务于训练期，不进入线上推理。

这样切分的直接好处：**"哪个病更好预测"这个问题，不需要改代码就能回答**——两条链路吃同一份输入、跑同一套指标、用同一个对比视图。

---

## 2. 各层职责与边界

| 层 | 职责 | 不做什么 | 关键产物 |
|---|---|---|---|
| 数据层 | 把 UCI 原始文件读成统一记录；字段映射、单位统一、质量检查 | 不做任何变换、不填充、不缩放 | `data/raw/*.csv`、`data/processed/*.parquet`、数据字典 |
| 特征层 | 一份 `FeatureSpec` 声明字段语义；预处理流水线（缺失填充、标准化/独热、派生特征） | 不决定用哪个模型、不切分评价口径 | `sklearn.Pipeline`、训练/验证/测试划分 |
| 模型层 | 每病种训练 LR/RF/XGBoost，交叉验证横评，定主模型与阈值，封装成 `ModelBundle` | 不接触界面、不拼接字符串 | `models/heart.pkl`、`models/diabetes.pkl`、`metrics.json` |
| 推理层 | `predict(disease, record)` 单一入口：校验 → 预处理 → 预测 → 分级 → 解释组装 | 不含任何训练逻辑，不打印、不画图 | `Prediction` 对象 |
| 应用层 | Streamlit 表单、概率与分级、Top-k 因素、双病对比、批量 CSV、模型卡 | 不做算法计算，只做展示与调用 | 页面 |

界面层"零算法"是硬约束：所有计算都必须能在命令行复现，否则汇报时的数字和演示时的数字会打架。

---

## 3. 四个核心数据契约

层与层之间只传这四种结构，是这套架构能"层内可替换"的根本原因。

```python
PatientRecord   = dict          # 原始语义字段：age, sex, trestbps, chol, glucose, bmi, ...
FeatureMatrix   = (X: np.ndarray, y: np.ndarray, names: list[str])
ModelBundle     = {preprocess, model, threshold, metrics, explainer, feature_names}
Prediction      = {disease, prob, level, top_factors: [(name, contribution)], model_version}
```

- `PatientRecord` 用**语义名**（`trestbps` 而非 `f0`），保证界面上填的和报告里写的是同一个东西。
- `ModelBundle` 把"模型"扩展成"模型 + 阈值 + 指标 + 解释器"。这是双病对比能成立的关键：阈值不是全局常量，而是各病种在自己的验证集上按召回优先定出来的。
- `Prediction` 里带 `model_version`，避免"这张图是哪个模型跑出来的"说不清。

---

## 4. 两条时序

**训练期（离线，跑一次）**

```
适配器载入 → 质量检查 → 分层切分(60/20/20) → 特征流水线 fit(仅训练集)
   → 三模型 5 折 CV → 选主模型 → 验证集上扫阈值 → 测试集只评一次
   → metrics.json / 特征重要性图 / 混淆矩阵 → 打包 ModelBundle
```

**推理期（在线，每次请求）**

```
表单 dict → 校验(范围/单位/缺失) → bundle.preprocess.transform → model.predict_proba
   → 概率 ≥ 阈值 ? 阳性 : 阴性 → 概率分档(低/中/高) → explainer 取 Top-k → Prediction
```

两条时序共享同一份 `preprocess`，杜绝"训练时标准化、推理时忘了标准化"这类最常见的翻车。

---

## 5. 三个设计决策及其理由

**① 为什么三个模型都留，而不是只留 XGBoost？**
汇报的核心是"特征重要性"，而三种模型给的是三种证据：LR 给方向与系数（可解释、可写进病历话术），RF 给不纯度重要性（非线性、稳健），XGBoost 给增益重要性（通常精度最高）。三者结论一致 → 结论可信；不一致 → 本身就是可讲的发现（例如年龄在 LR 里线性显著，在树模型里被血压/血糖的组合掩盖）。只留一个模型，这段分析就没了。

**② 为什么阈值要单独调，不用 0.5？**
慢病筛查场景漏诊代价远大于误诊，0.5 是"数学上默认"，不是"临床上合理"。在验证集上按"召回 ≥ 目标值前提下最大化特异度"定阈值，才能让 Recall 这个指标真正被优化，也才有资格谈"哪个病更容易被识别"。

**③ 为什么特征要一份契约，而不是各数据集各写一套？**
Pima 是 8 列、Heart 是 13 列，字段名和单位都不同（`chol` mg/dl、`glucose` mg/dl，血压 mmHg）。用 `FeatureSpec` 显式声明"类型/单位/合理区间/缺失策略"，才能在界面上用同一套校验规则、在报告里用同一张字段表，也才能在数据层就拦住"血压填 1200"这种输入。

---

## 6. 与"逻辑架构"配套的目录

```
chronic-risk/
├─ data/{raw,processed}/          # 原始与清洗后数据、数据字典
├─ src/
│  ├─ config.py                   # TOML 配置与路径解析
│  ├─ data/adapters.py            # 两个数据集适配器 → 统一 PatientRecord
│  ├─ features/spec.py            # FeatureSpec + 预处理流水线
│  ├─ models/train.py             # 三模型 CV、选型、阈值、打包 ModelBundle
│  ├─ models/explain.py           # 系数 / 不纯度 / 增益 → Top-k 因素
│  └─ serve/predictor.py          # Predictor 门面（推理层唯一入口）
├─ app/streamlit_app.py           # 应用层：表单 / 对比 / 批量 / 模型卡
├─ configs/config.toml            # 数据、模型、阈值策略、随机种子、字段契约
├─ scripts/fetch_data.py          # 下载两个公开数据集
├─ tests/smoke_test.py            # 端到端自检（不依赖 pytest）
├─ models/*.pkl  reports/*.json   # 产物（实际落在 outputs/）
└─ figs/architecture.png          # 本图
```

---

## 7. 这套架构的边界（写进汇报的"局限"更可信）

- 两个数据集样本量小（303 / 768），且人群、采集年代不同，**跨数据集迁移不可谈**；结论只在各自数据集内成立。
- 标签是"是否患病"，不是"未来 N 年发病风险"，因此输出应表述为**风险概率**，不是"患病预测"。
- 特征重要性是**模型内相关性**，不是因果；`sex`、`age` 这类不可干预变量进入 Top-k 时，应单独说明其"分层价值"而非"干预价值"。
- 无外部验证集，AUC 存在乐观偏差，汇报时应给出 CV 均值 ± 标准差，而不是单一测试集数字。
