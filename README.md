# 慢病风险预测（心脏病 / 糖尿病双病种）

一个可以在一台笔记本上跑完的完整小系统：读入体检/病历指标 → 输出两种慢病的风险概率 → 说清"为什么是这个分数"。

- 数据：UCI Heart Disease（303 例）、Pima Indians Diabetes（768 例），公开数据，无需伦理审批
- 模型：逻辑回归 / 随机森林 / XGBoost 横评，5 折分层交叉验证，按召回优先定阈值
- 评估：AUC-ROC、Recall、Precision、F1、混淆矩阵，双病种同口径对比
- 解释：全局特征重要性（系数 / 不纯度 / 增益）+ 单样本遮挡法贡献
- 界面：Streamlit 表单、双病对比、批量 CSV、模型卡

> 仅用于课程演示与方法对比，不构成任何医学诊断建议。

## 0. 两个界面，别搞混

| 入口 | 用途 | 说明 |
|---|---|---|
| `streamlit_app.py`（根目录） | **公网单页版**，部署到 Streamlit Community Cloud | 左侧选病种 → 逐项填 13 / 8 个指标 → 点预测出概率与低/中/高 → 首次访问自动训练，仓库里不放模型文件。部署步骤见 [DEPLOY.md](DEPLOY.md) |
| `app/streamlit_app.py` | 本机分析版，四个页签 | 单病种 / 双病对比 / 批量 CSV / 模型卡，读 `outputs/models/*.joblib`，配合 `python -m src.models.train` 使用 |

---

## 1. 跑起来

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements-dev.txt                # 本地完整版；只跑公网页用 requirements.txt

python scripts/fetch_data.py        # 把两个 CSV 下到 data/raw/
python -m src.models.train          # 训练 + 出图 + 写 outputs/
python tests/smoke_test.py          # 端到端自检
streamlit run streamlit_app.py      # 公网单页版（自动训练，不依赖 outputs/）
streamlit run app/streamlit_app.py  # 本机分析版（四页签，读 outputs/models）
```

Windows 上也可以直接用 `.\run.ps1 data|train|test|app`（会自动把项目内的 `.deps` 加进 `PYTHONPATH`）。

产物：

```
outputs/
├─ models/{heart,diabetes}.joblib   # ModelBundle：预处理 + 模型 + 阈值 + 指标 + 解释器 + 基线
├─ metrics.json                     # 全部指标、CV 结果、特征重要性
└─ reports/
   ├─ summary.md                    # 双病种对比表
   ├─ {disease}_panel.png           # ROC + 重要性 拼图
   ├─ {disease}_importance.csv
   └─ {disease}_data_quality.csv    # 缺失率 / 越界数，直接进报告
```

## 2. 目录与分层

| 层 | 文件 | 关键职责 |
|---|---|---|
| 数据层 | `src/data/adapters.py` | 两个数据集 → 统一 `(X, y)`；Pima 的 0 当缺失、Heart 的 0-4 标签合并 |
| 特征层 | `src/features/spec.py` | `FeatureSpec` 字段契约；数值标准化、类别独热、缺失填补；输入校验 |
| 模型层 | `src/models/train.py` | 三模型 CV → 选主模型 → 定阈值 → 测试集只评一次 → 打包 |
| 模型层 | `src/models/explain.py` | 全局重要性三通道 + 单样本遮挡法 |
| 推理层 | `src/serve/predictor.py` | `predict / predict_all / predict_frame`，界面唯一入口 |
| 应用层 | `app/streamlit_app.py` | 表单、对比、批量、模型卡；不含算法 |

层与层之间只传四种结构：`PatientRecord`（dict）→ `FeatureMatrix` → `ModelBundle` → `Prediction`。

## 3. 三个必须讲清楚的设计点

**阈值不是 0.5。** 筛查场景漏诊代价远大于误诊。`configs/config.toml` 里 `threshold_policy = "recall_first"`，在验证集上取"召回 ≥ 下限前提下特异度最高"的点。所以 Recall 是被真正优化的，而不是碰巧好看。想换策略改一行：`youden` / `fixed`。

**测试集只评一次。** 选模型看 5 折 CV，定阈值看验证集，测试集仅在最后使用。这样汇报里的数字才站得住。

**双病对比是同口径的。** 两个病种各自 `ModelBundle` 自带阈值与指标，界面用同一套字段（`age` 等公共字段只填一次）喂两条链路，所以"哪个病更容易被识别"可以直接比 Recall / AUC。

## 4. 换数据 / 加病种

1. 在 `configs/config.toml` 里加一个 `[diseases.xxx]`，声明 `dataset_kind`、`target`、以及每个特征的类型/单位/合理区间；
2. 在 `src/data/adapters.py` 的 `ADAPTERS` 里注册一个读取函数；
3. `python -m src.models.train --disease xxx`。

界面、校验、解释、批量预测都不用改——它们全部从 `FeatureSpec` 读。

## 5. 这套代码在本机跑出来的结果（v3：第二轮优化后）

| 病种 | 主模型 | 阈值（校准后概率） | 测试 AUC | Recall | Precision | F1 | 漏诊 | Brier |
|---|---|---|---|---|---|---|---|---|
| 心脏病（去重后 302 例） | random_forest | 0.382 | 0.901 | 0.857 | 0.774 | 0.814 | 4/28 | 0.133 |
| 糖尿病（768 例） | logistic | 0.270 | 0.813 | 0.833 | 0.570 | 0.677 | 9/54 | 0.174 |

四模型 5 折 CV（AUC）：心脏病 LR 0.872 / RF 0.894 / XGB 0.865 / HGB 0.858；糖尿病 LR 0.832 / RF 0.815 / XGB 0.804 / HGB 0.785。

**外部验证（617 例，编码对齐后）：AUC 0.803 · Recall 0.865 · 漏诊 50/617 · Brier 0.183 · ECE 0.082**（第一轮 v2：AUC 0.793 · Recall 0.754 · 漏诊 91）。

第二轮优化（注意力审计 + 全特征 dropout + 糖尿病孟加拉外部集）见 [docs/OPTIMIZATION_ROUND2.md](docs/OPTIMIZATION_ROUND2.md)。
完整前后对比、消融与结论见 [`docs/IMPROVEMENT_REPORT.md`](docs/IMPROVEMENT_REPORT.md)，
外部验证可复现脚本为 `scripts/external_validation.py`。

## 6. 已知坑

- **Pima 的 0**：`glucose / bloodpressure / skinthickness / insulin / bmi` 的 0 是"没测"而不是"测得 0"，适配器里已转 NaN，别在报告里把这 5 列的均值当真实均值。
- **Kaggle 版 heart.csv 的标签是反的**：文件里 `target=1` 其实是"无病"。适配器用 `oldpeak / ca / exang` 三个标志物自动判方向并翻转（阳性组 ST 压低更高才不改），否则页面上的"风险概率"实际是"健康概率"，Recall 也会算在健康人头上。这条本身就是很好的汇报素材：**拿到数据集第一件事是验标签方向**。
- **样本量小**：303 / 768，AUC 的置信区间很宽，汇报给 CV 均值 ± 标准差，别只给一个数。
- **特征重要性 ≠ 因果**：`sex`、`age` 进 Top 榜说明模型在用它做分层，不代表"改变它就能改变风险"。
- **不能跨数据集迁移**：两个队列人群、年代、采集口径都不同，只能各自内部评估。
- **"心脏病准确率 95%"怎么来的**：常见做法是先把全体样本标准化 / 挑特征 / 调阈值，再在同一切分上报准确率，等于提前看过测试集；本项目的测试集只在最后用一次，所以数字会低一些（AUC 0.94 / 0.81），但可复现。汇报时把这两条放在一起讲，比单纯追高数字更像做过研究。
