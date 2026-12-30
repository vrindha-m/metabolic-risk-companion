"""SHAP explanations + CVD-vs-diabetes feature overlap (shared-risk evidence)."""
import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier

# Same clinical concept, different column names per dataset (CVD, diabetes)
CONCEPTS = {
    "age": ("age", "Age"),
    "blood_pressure": ("trestbps", "BloodPressure"),
    "glycaemia": ("fbs", "Glucose"),
}


def fit_xgb(X, y, seed=42):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05,
                         subsample=.9, eval_metric="logloss", random_state=seed).fit(X, y)


def shap_values(model, X):
    """Exact tree SHAP values via XGBoost's built-in pred_contribs.
    Last column = bias, so it is dropped."""
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return contribs[:, :-1]


def importance(sv, X):
    """Share of total mean |SHAP| per feature (sums to 1)."""
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns)
    return imp / imp.sum()


def overlap_report(imp_cvd, imp_dia, k=5):
    rc, rd = imp_cvd.rank(ascending=False), imp_dia.rank(ascending=False)
    rows = []
    for concept, (c, d) in CONCEPTS.items():
        rows.append({"concept": concept, "cvd_feature": c, "dia_feature": d,
                     "cvd_share": round(float(imp_cvd[c]), 3), "dia_share": round(float(imp_dia[d]), 3),
                     "cvd_rank": int(rc[c]), "dia_rank": int(rd[d]),
                     "in_top_k_both": bool(rc[c] <= k and rd[d] <= k)})
    shared_cvd = sum(imp_cvd[c] for c, _ in CONCEPTS.values())
    shared_dia = sum(imp_dia[d] for _, d in CONCEPTS.values())
    return {"concepts": rows, "k": k,
            "shared_concepts_share_of_total_importance": {"cvd": round(float(shared_cvd), 3),
                                                          "diabetes": round(float(shared_dia), 3)},
            "top_features": {"cvd": list(imp_cvd.sort_values(ascending=False).index[:k]),
                             "diabetes": list(imp_dia.sort_values(ascending=False).index[:k])}}


def patient_drivers(model, X_row, top=3):
    """Top SHAP drivers for ONE patient (X_row: 1-row DataFrame). Feeds the LLM layer later."""
    sv = shap_values(model, X_row)[0]
    s = pd.Series(sv, index=X_row.columns)
    s = s.reindex(s.abs().sort_values(ascending=False).index)[:top]
    return [{"feature": f, "value": float(X_row[f].iloc[0]),
             "effect": "raises risk" if v > 0 else "lowers risk", "shap": round(float(v), 3)}
            for f, v in s.items()]