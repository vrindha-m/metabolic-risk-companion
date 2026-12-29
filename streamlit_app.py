"""Streamlit dashboard. Same models and score as the Django app (risk/ml.py)."""
import streamlit as st
from risk import ml, wearable

st.set_page_config(page_title="Metabolic Risk Companion", layout="wide")
st.title("Metabolic Risk Companion")
st.caption("Educational research prototype, not a medical diagnosis.")

state = ml.get_state()
name = st.selectbox("Example patient", list(state["presets"]))
preset = state["presets"][name]
view = st.radio("View", ["Individual", "Clinician", "Employer / Insurer"], horizontal=True)

values = {}
with st.form("patient"):
    cols = st.columns(3)
    groups = [("Heart", "h_", state["heart_cols"]), ("Diabetes", "d_", state["dia_cols"])]
    for box, (title, prefix, fields) in zip(cols, groups):
        box.subheader(title)
        for f in fields:
            k = prefix + f
            values[k] = box.text_input(ml.label(f), preset.get(k, ""), key=f"{name}_{k}", help=ml.HINTS.get(f))
    cols[2].subheader("Lipids and wearable (optional)")
    extra = [("tg", "Triglycerides (mg/dl)"), ("hdl", "HDL (mg/dl)")] + list(wearable.FIELDS)
    for k, label in extra:
        values[k] = cols[2].text_input(label, str(preset.get(k, "")), key=f"{name}_{k}")
    go = st.form_submit_button("Calculate risk")

if go:
    try:
        r = ml.predict(values)
    except Exception as e:
        st.error(f"Check the values: {e}")
        st.stop()
    a, b, c = st.columns(3)
    a.metric("Combined score", r["score"], r["level"].upper(), delta_color="off")
    if view == "Employer / Insurer":
        b.metric("Metabolic burden", f'{r["burden_pct"]}%')
    else:
        b.metric("Heart risk", f'{r["p_cvd"]}%')
        c.metric("Diabetes risk", f'{r["p_dia"]}%')
        st.write(r["summary"])
    if view == "Clinician":
        st.subheader("SHAP drivers")
        st.table(r["cvd_drivers"] + r["dia_drivers"])
        st.subheader("Metabolic syndrome checks")
        st.table(r["criteria"])
