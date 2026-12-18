"""应用层：Streamlit 界面。这里只做展示与调用，不含任何算法逻辑。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                      # noqa: E402
from src.features.spec import Feature                   # noqa: E402
from src.serve.predictor import get_predictor           # noqa: E402

st.set_page_config(page_title="慢病风险预测", page_icon="🩺", layout="wide")


@st.cache_resource
def _predictor():
    return get_predictor()


@st.cache_data
def _metrics():
    path = ROOT / "outputs" / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


pred = _predictor()
if not pred.bundles:
    st.error("还没有训练好的模型。先在项目根目录运行：`python -m src.models.train`")
    st.stop()

cfg = load_config()
META = {k: {"label": d["label"], "key": k} for k, d in cfg["diseases"].items()}


def union_features() -> list[Feature]:
    """两个病种的字段取并集（age 等公共字段只出现一次），用于"同一份记录"对比。"""
    seen, out = set(), []
    for k in pred.bundles:
        for f in pred.spec(k).features:
            if f.name in seen:
                continue
            seen.add(f.name)
            out.append(f)
    return out


def widget(f: Feature, prefix: str, value=None):
    val = value if value is not None else f.default
    if f.is_numeric:
        lo = f.low if f.low is not None else 0.0
        hi = f.high if f.high is not None else 100.0
        v = float(val if val is not None else (lo + hi) / 2)
        step = 1.0 if hi - lo > 20 else 0.1
        return st.number_input(f"{f.label}（{f.unit}）" if f.unit else f.label,
                               min_value=float(lo), max_value=float(hi),
                               value=min(max(v, lo), hi), step=step, key=f"in_{prefix}_{f.name}")
    codes = f.option_codes
    labels = [f.options[c] for c in codes]
    idx = codes.index(str(int(val))) if val is not None and str(int(val)) in codes else 0
    label = st.selectbox(f.label, labels, index=idx, key=f"in_{prefix}_{f.name}")
    return float(codes[labels.index(label)])


def show_result(res: dict, compact: bool = False):
    p = res["prob"]
    c1, c2, c3 = st.columns([1.1, 1, 1])
    c1.metric(res["label"] + " 风险概率", f"{p:.1%}")
    c2.metric("风险分级", res["level"])
    c3.metric("判定", "阳性（高于阈值）" if res["positive"] else "阴性（低于阈值）")
    st.progress(min(max(p, 0.0), 1.0))
    st.caption(f"阈值 {res['threshold']:.3f} · 主模型 {res['model']} · "
               f"概率来自 {res['model']} 的 predict_proba，未经阈值二值化")

    if res["warnings"]:
        for w in res["warnings"]:
            st.warning(w, icon="⚠️")

    if compact:
        return
    st.markdown("**这次分数主要是被哪些指标推动的**（把该指标换成人群基线后概率的变化）")
    df = pd.DataFrame([{
        "指标": r["label"],
        "本次取值": round(r["value"], 3),
        "概率变化": f"{r['delta'] * 100:+.1f} 个百分点",
        "方向": r["direction"],
    } for r in res["top_factors"]])
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption("单样本贡献用遮挡法（occlusion）计算，模型无关；正数表示该指标高于基线、推高风险。")


# ------------------------------------------------------------------ 页面
st.title("🩺 慢病风险预测")
st.caption("心脏病 / 糖尿病双病种 · 逻辑回归 / 随机森林 / XGBoost 横评 · 概率 + 关键因素")

tab1, tab2, tab3, tab4 = st.tabs(["单病种预测", "双疾病对比", "批量预测", "模型卡"])

with tab1:
    key = st.selectbox("选择病种", list(pred.bundles),
                       format_func=lambda k: META.get(k, {}).get("label", k))
    spec = pred.spec(key)
    with st.form("single"):
        cols = st.columns(2)
        record = {}
        for i, f in enumerate(spec.features):
            with cols[i % 2]:
                record[f.name] = widget(f, "single")
        ok = st.form_submit_button("预测", type="primary")
    if ok:
        show_result(pred.predict(key, record))

with tab2:
    st.markdown("同一份记录分别进入两条病种链路，比较两者的可识别性。")
    feats = union_features()
    with st.form("both"):
        cols = st.columns(2)
        record = {}
        for i, f in enumerate(feats):
            with cols[i % 2]:
                record[f.name] = widget(f, "both")
        ok = st.form_submit_button("两个病都预测", type="primary")
    if ok:
        results = pred.predict_all(record)
        c1, c2 = st.columns(2)
        for (k, res), col in zip(results.items(), [c1, c2]):
            with col:
                show_result(res, compact=True)
        chart = pd.DataFrame({"病种": [r["label"] for r in results.values()],
                              "风险概率": [r["prob"] for r in results.values()]})
        st.bar_chart(chart.set_index("病种"))
        st.caption("同一套指标、同一个阈值策略；概率高低只说明模型在该病种上的可分离程度，不代表真实患病率。")

with tab3:
    st.markdown("上传 CSV（表头须与字段名一致），按所选病种批量打分。")
    up = st.file_uploader("选择 CSV", type=["csv"])
    key3 = st.selectbox("病种", list(pred.bundles), key="batch_key",
                        format_func=lambda k: META.get(k, {}).get("label", k))
    if up is not None:
        try:
            df = pd.read_csv(up)
            out = pred.predict_frame(key3, df)
            st.dataframe(out, use_container_width=True)
            st.download_button("下载结果 CSV",
                               out.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"{key3}_predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"处理失败：{e}")

with tab4:
    for k in pred.bundles:
        with st.expander(META.get(k, {}).get("label", k), expanded=(k == list(pred.bundles)[0])):
            card = pd.DataFrame([pred.model_card(k)]).T.rename(columns={0: "值"})
            st.table(card.astype(str))
            m = _metrics().get("diseases", {}).get(k, {})
            if m.get("candidates"):
                cv = pd.DataFrame({name: {"AUC": v["roc_auc"]["mean"], "Recall": v["recall"]["mean"],
                                          "F1": v["f1"]["mean"]}
                                   for name, v in m["candidates"].items()}).T
                st.markdown("**三模型 5 折交叉验证（训练集）**")
                st.dataframe(cv.round(3))
            if m.get("importance"):
                imp = pd.DataFrame(m["importance"]).head(8)
                st.markdown("**特征重要性（前 8）**")
                st.bar_chart(imp.set_index("label")["importance"])
    st.caption("本系统仅用于课程演示与方法对比，不构成任何医学诊断建议。")
