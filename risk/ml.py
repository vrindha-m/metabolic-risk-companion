"""Model layer for the dashboard.

Self-contained: only needs data/raw/heart.csv and data/raw/diabetes.csv.
Trains the same XGBoost models as Stage 2/4 once at first request, then
serves predictions, SHAP drivers (XGBoost pred_contribs) and the
comorbidity score (same formula as src/scoring/comorbidity.py).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier

from . import wearable

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
HEART_FILE = "heart.csv"
DIA_FILE = "diabetes.csv"
TARGET_NAMES = ("target", "Outcome", "outcome", "class", "num")
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

LABELS = {
    "age": "Age (years)", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting BP, systolic (mmHg)",
    "chol": "Cholesterol (mg/dl)", "fbs": "Fasting sugar > 120", "restecg": "Resting ECG",
    "thalach": "Max heart rate", "exang": "Exercise angina", "oldpeak": "ST depression (oldpeak)",
    "slope": "ST slope", "ca": "Major vessels (ca)", "thal": "Thal result",
    "Pregnancies": "Pregnancies", "Glucose": "Glucose (mg/dl)", "BloodPressure": "Diastolic BP (mmHg)",
    "SkinThickness": "Skin thickness (mm)", "Insulin": "Insulin (mu U/ml)", "BMI": "BMI",
    "DiabetesPedigreeFunction": "Diabetes pedigree", "Age": "Age (years)",
}
HINTS = {
    "sex": "1 = male, 0 = female", "cp": "0 to 3", "fbs": "1 = yes, 0 = no", "restecg": "0 to 2",
    "exang": "1 = yes, 0 = no", "slope": "0 to 2", "ca": "0 to 3", "thal": "dataset coding",
}
PRESET_QUANTILES = {"low": 0.05, "moderate": 0.50, "high": 0.95}
PRESET_LIPIDS = {"low": ("110", "55"), "moderate": ("165", "42"), "high": ("230", "30")}


def label(col):
    return LABELS.get(col, col)


# ---------------- model + SHAP (same as src/explain/shap_analysis.py) ----------------
def fit_xgb(X, y, seed=42):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05,
                         subsample=.9, eval_metric="logloss", random_state=seed).fit(X, y)


def shap_values(model, X):
    """Exact tree SHAP via XGBoost pred_contribs. Last column is the bias, dropped."""
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return contribs[:, :-1]


def patient_drivers(model, X_row, top=3):
    sv = shap_values(model, X_row)[0]
    s = pd.Series(sv, index=X_row.columns)
    s = s.reindex(s.abs().sort_values(ascending=False).index)[:top]
    out = []
    for f, v in s.items():
        val = X_row[f].iloc[0]
        out.append({"feature": f, "label": label(f),
                    "value": "missing" if pd.isna(val) else f"{val:g}",
                    "up": bool(v > 0), "effect": "raises risk" if v > 0 else "lowers risk",
                    "shap": round(float(v), 3)})
    return out


# ---------------- data ----------------
def _load(filename, fix_inverted, zeros_missing):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} kaanunnilla. data/raw folder-il {filename} undennu urappakkuka.")
    df = pd.read_csv(path)
    tcol = next((c for c in TARGET_NAMES if c in df.columns), df.columns[-1])
    y = (pd.to_numeric(df[tcol], errors="coerce").fillna(0) > 0).astype(int)
    X = df.drop(columns=[tcol]).apply(pd.to_numeric, errors="coerce")
    flipped = False
    if fix_inverted and y.mean() > 0.5:   # Cleveland: ~45% disease; >50% means label is inverted
        y, flipped = 1 - y, True
    if zeros_missing:
        for c in ZERO_AS_MISSING:
            if c in X.columns:
                X[c] = X[c].replace(0, np.nan)
    return X.reset_index(drop=True), y.reset_index(drop=True), flipped


def _pick(model, X, q):
    p = model.predict_proba(X)[:, 1]
    return int(np.argmin(np.abs(p - q)))


def _row_strings(X, i, prefix):
    out = {}
    for c in X.columns:
        v = X.iloc[i][c]
        out[prefix + c] = "" if pd.isna(v) else f"{v:g}"
    return out


@lru_cache(maxsize=1)
def get_state():
    Xh, yh, flipped = _load(HEART_FILE, fix_inverted=True, zeros_missing=False)
    Xd, yd, _ = _load(DIA_FILE, fix_inverted=False, zeros_missing=True)
    mh, md = fit_xgb(Xh, yh), fit_xgb(Xd, yd)
    presets = {}
    for name, q in PRESET_QUANTILES.items():
        p = {}
        p.update(_row_strings(Xh, _pick(mh, Xh, q), "h_"))
        p.update(_row_strings(Xd, _pick(md, Xd, q), "d_"))
        p["tg"], p["hdl"] = PRESET_LIPIDS[name]
        p.update(wearable.preset_inputs(name))
        presets[name] = p
    print(f"[dashboard] heart rows={len(Xh)} diabetes rows={len(Xd)} heart label auto-flipped={flipped}")
    return {
        "heart_model": mh, "dia_model": md,
        "heart_cols": list(Xh.columns), "dia_cols": list(Xd.columns),
        "heart_defaults": {c: float(Xh[c].median()) for c in Xh.columns},
        "dia_defaults": {c: float(Xd[c].median()) for c in Xd.columns},
        "presets": presets,
    }


# ---------------- scoring ----------------
def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def _isnan(v):
    return v != v


def metabolic_burden(sbp, dbp, glucose, bmi, tg, hdl, sex):
    """NCEP-style criteria. Only criteria with data are counted; burden = met / counted."""
    crit = []

    def add(name, shown, met):
        crit.append({"name": name, "shown": shown, "met": bool(met)})

    bp_parts = []
    if not _isnan(sbp):
        bp_parts.append(sbp >= 130)
    if not _isnan(dbp):
        bp_parts.append(dbp >= 85)
    if bp_parts:
        s = "/".join(f"{v:g}" for v in (sbp, dbp) if not _isnan(v))
        add("Blood pressure >= 130/85", s, any(bp_parts))
    if not _isnan(glucose):
        add("Glucose >= 100 mg/dl", f"{glucose:g}", glucose >= 100)
    if not _isnan(bmi):
        add("BMI >= 25 (waist substitute)", f"{bmi:g}", bmi >= 25)
    if not _isnan(tg):
        add("Triglycerides >= 150 mg/dl", f"{tg:g}", tg >= 150)
    if not _isnan(hdl):
        cut = 50 if (not _isnan(sex) and sex == 0) else 40
        add(f"HDL < {cut} mg/dl", f"{hdl:g}", hdl < cut)
    burden = sum(c["met"] for c in crit) / len(crit) if crit else 0.0
    return burden, crit


def comorbidity_score(p_cvd, p_dia, burden):
    parts = {"cvd": 0.30 * p_cvd, "dia": 0.30 * p_dia,
             "interaction": 0.25 * p_cvd * p_dia, "mets": 0.15 * burden}
    score = sum(parts.values())
    return round(score, 3), level_of(score), {k: round(v, 3) for k, v in parts.items()}


def level_of(score):
    return "low" if score < 0.30 else "moderate" if score < 0.60 else "high"


ADVICE = {
    "low": "Keep it up: regular activity (about 150 minutes a week), balanced diet, good sleep, and a yearly check-up.",
    "moderate": "Worth acting on: cut sugar and refined carbs, add daily walking, watch weight and blood pressure, and get a check-up with lab tests in the next few months.",
    "high": "Please see a doctor soon for a proper check-up. Meanwhile reduce sugar and salt, stay active as advised, and avoid smoking.",
}


def plain_summary(level, score, p_cvd, p_dia, cvd_d, dia_d, crit, autonomic=None):
    met = sum(c["met"] for c in crit)
    parts = [f"Your combined heart + diabetes risk is {level.upper()} ({score * 100:.0f} out of 100)."]
    if cvd_d:
        parts.append(f"Heart risk is {p_cvd * 100:.0f}%; the biggest factors are "
                     + ", ".join(d["label"] for d in cvd_d) + ".")
    if dia_d:
        parts.append(f"Diabetes risk is {p_dia * 100:.0f}%; the biggest factors are "
                     + ", ".join(d["label"] for d in dia_d) + ".")
    if crit:
        parts.append(f"{met} of {len(crit)} metabolic syndrome checks are above the healthy limit.")
    if autonomic is not None:
        band = "low" if autonomic < 0.33 else "moderate" if autonomic < 0.66 else "high"
        parts.append(f"Your wearable data (heart rate variability, resting heart rate, sleep, activity) "
                     f"shows {band} body stress, which is included in the score.")
    parts.append(ADVICE[level])
    return " ".join(parts)


def _row(get, prefix, cols):
    return pd.DataFrame([[_num(get.get(prefix + c, "")) for c in cols]], columns=cols, dtype=float)


def predict(get):
    st = get_state()
    xh = _row(get, "h_", st["heart_cols"])
    xd = _row(get, "d_", st["dia_cols"])
    p_cvd = float(st["heart_model"].predict_proba(xh)[0, 1])
    p_dia = float(st["dia_model"].predict_proba(xd)[0, 1])
    cvd_d = patient_drivers(st["heart_model"], xh)
    dia_d = patient_drivers(st["dia_model"], xd)

    def pick(df, col):
        return float(df[col].iloc[0]) if col in df.columns else float("nan")

    burden, crit = metabolic_burden(
        sbp=pick(xh, "trestbps"), dbp=pick(xd, "BloodPressure"), glucose=pick(xd, "Glucose"),
        bmi=pick(xd, "BMI"), tg=_num(get.get("tg", "")), hdl=_num(get.get("hdl", "")),
        sex=pick(xh, "sex"))
    base, _, parts = comorbidity_score(p_cvd, p_dia, burden)
    idx, idx_parts = wearable.autonomic_index(
        rmssd=_num(get.get("w_rmssd", "")), lf_hf=_num(get.get("w_lfhf", "")),
        rhr=_num(get.get("w_rhr", "")), sleep=_num(get.get("w_sleep", "")),
        steps=_num(get.get("w_steps", "")))
    score = round(wearable.fuse(base, idx), 3)
    level = level_of(score)
    return {
        "p_cvd": f"{p_cvd * 100:.0f}", "p_dia": f"{p_dia * 100:.0f}",
        "p_cvd_raw": round(p_cvd * 100), "p_dia_raw": round(p_dia * 100),
        "score": f"{score:.3f}", "score_pct": round(score * 100), "level": level,
        "base_score": f"{base:.3f}", "has_wearable": idx is not None,
        "autonomic": None if idx is None else f"{idx:.2f}",
        "autonomic_pct": 0 if idx is None else round(idx * 100),
        "autonomic_parts": [{"name": k, "pct": round(v * 100)} for k, v in idx_parts.items()],
        "fusion_w": f"{wearable.FUSION_WEIGHT:.2f}", "clin_w": f"{1 - wearable.FUSION_WEIGHT:.2f}",
        "burden_pct": round(burden * 100), "parts": parts, "criteria": crit,
        "cvd_drivers": cvd_d, "dia_drivers": dia_d,
        "summary": plain_summary(level, score, p_cvd, p_dia, cvd_d, dia_d, crit, idx),
    }
