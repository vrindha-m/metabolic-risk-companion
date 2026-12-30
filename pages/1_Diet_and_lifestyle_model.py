"""NHANES model that takes diet, lifestyle and HbA1c as inputs."""
import streamlit as st
from src.models import nhanes_ablation as na

st.title("Diet, lifestyle and HbA1c model")
st.caption("Logistic Regression on NHANES (US adults). Probability of already having a diagnosis, "
           "not of getting one later. Not medical advice.")

@st.cache_resource
def fit():
    x = na.load()
    cols = na.SETS["clinical+lifestyle+diet+hba1c"]
    out = {}
    for t in ["diabetes", "cvd"]:
        d = x[x[t].notna()]
        out[t] = na.models(0)["Logistic Regression"].fit(d[cols], d[t].astype(int))
    return out, cols, x[cols].median()

m, cols, med = fit()
with st.form("f"):
    boxes = st.columns(3)
    v = {c: boxes[i % 3].number_input(c, value=float(round(med[c], 1))) for i, c in enumerate(cols)}
    st.caption("male: 1 = male, 0 = female. smoking: 0 never, 1 former, 2 current. activity: minutes a week.")
    go = st.form_submit_button("Calculate")
if go:
    row = na.pd.DataFrame([v])[cols]
    for box, (t, model) in zip(st.columns(2), m.items()):
        box.metric(t.upper(), f"{model.predict_proba(row)[0, 1]:.0%}")
