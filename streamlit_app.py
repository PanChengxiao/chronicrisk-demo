"""Streamlit Community Cloud 入口：单页公网版。

设计约束（针对公网部署）：
- 零本地产物依赖：首次访问时在内存里训练模型，仓库里不放 .joblib，
  避免 pickle 与云上库版本不一致导致的加载失败。
- 只依赖 streamlit / scikit-learn / pandas / numpy（见 requirements.txt）。
- 每次预测都走 src.serve.predictor.Predictor，界面里没有任何算法代码。

本地运行：streamlit run streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                       # noqa: E402
from src.features.spec import Feature                    # noqa: E402
from src.models.train import fit_disease                 # noqa: E402
from src.serve.predictor import Predictor                # noqa: E402

st.set_page_config(page_title="慢病风险预测 · 心脏病 / 糖尿病",
                   page_icon="🩺", layout="centered")

LEVEL_STYLE = {
    "低": ("#15803D", "低风险", "建议保持现有生活方式，按常规体检频率随访。"),
    "中": ("#B45309", "中风险", "建议近期复查相关指标，并咨询全科或专科医生。"),
    "高": ("#B91C1C", "高风险", "建议尽快就医做进一步检查，本结果不能替代诊断。"),
}


@st.cache_resource(show_spinner="首次访问，正在训练两个病种的模型（约 15 秒）……")
def get_predictor() -> Predictor:
    cfg = load_config()
    bundles = {}
    for key in cfg["diseases"]:
        bundle, _ = fit_disease(key, cfg, verbose=False)
        bundles[key] = bundle
    return Predictor.from_bundles(cfg, bundles)


def init_state(pred: Predictor, key: str) -> None:
    """给每个字段准备 session_state 初值，这样"示例"按钮可以直接改写。"""
    spec = pred.spec(key)
    for f in spec.features:
        skey = f"inp_{key}_{f.name}"
        if skey not in st.session_state:
            st.session_state[skey] = f.default


def apply_preset(pred: Predictor, key: str, values: dict) -> None:
    spec = pred.spec(key)
    for f in spec.features:
        st.session_state[f"inp_{key}_{f.name}"] = values.get(f.name, f.default)


def widget(f: Feature, key: str):
    """按字段契约渲染控件；数值型自动判断整数/小数。"""
    skey = f"inp_{key}_{f.name}"
    if f.is_numeric:
        lo = float(f.low if f.low is not None else 0.0)
        hi = float(f.high if f.high is not None else 100.0)
        default = float(st.session_state.get(skey, f.default if f.default is not None else lo))
        default = min(max(default, lo), hi)
        is_int = float(default).is_integer() and (hi - lo) >= 10 and f.unit in ("岁", "次", "bpm", "mmHg", "mg/dl", "mu U/ml", "mm")
        return st.number_input(
            f"{f.label}（{f.unit}）" if f.unit else f.label,
            min_value=int(lo) if is_int else lo,
            max_value=int(hi) if is_int else hi,
            step=1 if is_int else 0.1,
            format="%d" if is_int else "%.2f",
            key=skey,
            help=f"训练数据里的取值范围 {f.low:g}–{f.high:g}{(' ' + f.unit) if f.unit else ''}",
        )
    codes = f.option_codes
    current = st.session_state.get(skey, f.default)
    try:
        idx = codes.index(str(int(float(current))))
    except (TypeError, ValueError):
        idx = 0
    label = st.selectbox(f.label, [f.options[c] for c in codes], index=idx, key=skey,
                         help="选项含义见右侧括号内的编码，与 UCI 原始数据一致")
    return float(codes[[f.options[c] for c in codes].index(label)])


# ------------------------------------------------------------------ 页面
pred = get_predictor()
cfg = pred.cfg

st.title("🩺 慢病风险预测")
st.caption("输入体检/病历指标 → 输出心脏病或糖尿病的风险概率与风险分级。模型基于公开数据集训练，仅用于教学演示。")

disease = st.sidebar.radio(
    "选择疾病",
    options=list(pred.bundles),
    format_func=lambda k: pred.bundles[k]["label"],
)
spec = pred.spec(disease)
bundle = pred.bundles[disease]
init_state(pred, disease)

with st.sidebar:
    st.divider()
    st.markdown("**模型信息**")
    t = bundle["metrics"]["test"]
    st.write(f"- 主模型：`{bundle['selected_model']}`")
    st.write(f"- 判定阈值：`{bundle['threshold']:.2f}`")
    st.write(f"- 测试集 AUC：`{t['roc_auc']:.3f}`")
    st.write(f"- 测试集召回：`{t['recall']:.3f}`")
    st.write(f"- 训练样本：`{t['n']}` 例（阳性 {t['n_pos']}）")
    st.caption(f"阈值取法：{bundle['threshold_note']}")
    st.divider()
    with st.expander("患病率校正（可选）", expanded=False):
        use_prior = st.checkbox("按目标人群患病率校正概率", value=False,
                                help="先验校正：odds_adj = odds × [π₁/(1−π₁)] ÷ [π₀/(1−π₀)]")
        train_prev = bundle["dataset"]["n_pos"] / bundle["dataset"]["n_rows"]
        prev = st.number_input("目标人群患病率 π₁", min_value=0.01, max_value=0.99,
                               value=float(round(train_prev, 3)), step=0.01, format="%.2f",
                               disabled=not use_prior)
    st.divider()
    st.caption("数据来源：UCI Heart Disease（302 例，去重后）、Pima Indians Diabetes（768 例）。"
               "结论仅反映队列内的统计关联，不能用于真实诊断。")

PRESETS = {
    "heart": {
        "低风险示例": dict(age=36, sex=0, cp=2, trestbps=112, chol=180, fbs=0, restecg=0,
                          thalach=178, exang=0, oldpeak=0.0, slope=2, ca=0, thal=1),
        "高风险示例": dict(age=67, sex=1, cp=0, trestbps=160, chol=286, fbs=0, restecg=0,
                          thalach=108, exang=1, oldpeak=1.5, slope=1, ca=3, thal=2),
    },
    "diabetes": {
        "低风险示例": dict(pregnancies=1, glucose=85, bloodpressure=66, skinthickness=29,
                          insulin=80, bmi=26.6, diabetespedigree=0.351, age=31),
        "高风险示例": dict(pregnancies=8, glucose=183, bloodpressure=90, skinthickness=40,
                          insulin=300, bmi=45.0, diabetespedigree=1.40, age=55),
    },
}

with st.expander("不知道怎么填？点这里用示例数据", expanded=False):
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("填入低风险示例", use_container_width=True):
        apply_preset(pred, disease, PRESETS.get(disease, {}).get("低风险示例", {}))
        if "result" in st.session_state: del st.session_state["result"]
        st.rerun()
    if c2.button("填入高风险示例", use_container_width=True):
        apply_preset(pred, disease, PRESETS.get(disease, {}).get("高风险示例", {}))
        if "result" in st.session_state: del st.session_state["result"]
        st.rerun()

st.subheader(f"{bundle['label']} · 输入指标（{len(spec.features)} 项，全部需要填写）")
record = {}
cols = st.columns(2)
for i, f in enumerate(spec.features):
    with cols[i % 2]:
        record[f.name] = widget(f, disease)

st.write("")
predict_clicked = st.button("预测", type="primary", use_container_width=True)

if predict_clicked:
    st.session_state["result"] = pred.predict(
        disease, record, target_prevalence=(prev if use_prior else None))
    st.session_state["result_disease"] = disease
    st.session_state["result_prior"] = use_prior

result = st.session_state.get("result")
if result and st.session_state.get("result_disease") == disease:
    st.divider()
    prob = result["prob"]
    color, level_cn, advice = LEVEL_STYLE.get(result["level"], LEVEL_STYLE["中"])

    c1, c2 = st.columns([1, 1])
    c1.metric("风险概率", f"{prob:.1%}")
    c2.metric("风险分级", f"{result['level']}风险")
    st.progress(min(max(prob, 0.0), 1.0))

    st.markdown(
        f"<div style='padding:14px 16px;border-radius:12px;background:{color}14;"
        f"border-left:6px solid {color};margin:6px 0 10px 0'>"
        f"<span style='font-size:20px;font-weight:700;color:{color}'>{level_cn}</span>"
        f"<br><span style='color:#334155'>建议：{advice}</span></div>",
        unsafe_allow_html=True,
    )

    verdict = "达到判定阈值（判为阳性）" if result["positive"] else "低于判定阈值（判为阴性）"
    st.caption(f"{verdict} · 阈值 {result['threshold']:.2f} · 主模型 {result['model']}")

    if result["warnings"]:
        with st.expander(f"输入提示（{len(result['warnings'])} 条）", expanded=False):
            for w in result["warnings"]:
                st.write(f"- {w}")

    with st.expander("这个分数主要受哪些指标影响", expanded=True):
        rows = [{
            "指标": r["label"],
            "本次取值": round(r["value"], 3),
            "换成人群基线后概率变化": f"{r['delta'] * 100:+.1f} 个百分点",
            "方向": r["direction"],
        } for r in result["top_factors"]]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("遮挡法：把该指标替换成队列中位数/众数，观察概率变化。正数表示该指标把风险推高。")

st.divider()
st.caption("⚠️ 本页面为课程演示项目：模型在两个小样本公开数据集上训练，"
           "未经过外部验证，不构成医学建议，不能替代医生诊断。")
