"""NHANES 2017-March 2020: diet, lifestyle and HbA1c as model inputs, with ablation.
Labels are self-reported doctor diagnoses. Survey weights are not used."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RAW = Path("data/raw/nhanes")
OUT = Path("data/processed/nhanes_ablation.json")
CLINICAL = ["age", "male", "bmi", "waist", "sbp", "dbp", "chol", "hdl"]
LIFESTYLE = ["smoking", "drinks", "activity"]
DIET = ["kcal", "protein", "carb", "sugar", "fibre", "satfat", "sodium"]
SETS = {"clinical": CLINICAL,
        "clinical+lifestyle": CLINICAL + LIFESTYLE,
        "clinical+lifestyle+diet": CLINICAL + LIFESTYLE + DIET,
        "clinical+lifestyle+diet+hba1c": CLINICAL + LIFESTYLE + DIET + ["hba1c"]}

def load():
    def read(n):
        return pd.read_sas(RAW / f"P_{n}.xpt").set_index("SEQN")
    d = read("DEMO")
    for n in "BMX BPXO GHB TCHOL HDL DIQ MCQ SMQ ALQ PAQ DR1TOT".split():
        d = d.join(read(n))
    d = d[d.RIDAGEYR >= 20]
    x = pd.DataFrame(index=d.index)
    x["age"], x["male"] = d.RIDAGEYR, (d.RIAGENDR == 1).astype(int)
    x["bmi"], x["waist"] = d.BMXBMI, d.BMXWAIST
    x["sbp"] = d[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1)
    x["dbp"] = d[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)
    x["chol"], x["hdl"], x["hba1c"] = d.LBXTC, d.LBDHDD, d.LBXGH
    # 0 never, 1 former, 2 current
    x["smoking"] = np.select([d.SMQ020 == 2, d.SMQ040.isin([1, 2]), d.SMQ040 == 3], [0, 2, 1], np.nan)
    # drinks per drinking day, 0 for non-drinkers
    x["drinks"] = d.ALQ130.where(d.ALQ130 < 100)
    x.loc[(d.ALQ111 == 2) | (d.ALQ121.round() == 0), "drinks"] = 0
    # minutes of activity a week (vigorous counted once)
    total, known = 0, False
    for q, days, mins in [("PAQ605", "PAQ610", "PAD615"), ("PAQ620", "PAQ625", "PAD630"),
                          ("PAQ635", "PAQ640", "PAD645"), ("PAQ650", "PAQ655", "PAD660"),
                          ("PAQ665", "PAQ670", "PAD675")]:
        v = d[days].where(d[days] <= 7) * d[mins].where(d[mins] < 7000)
        total = total + v.where(d[q] != 2, 0).fillna(0)
        known = known | d[q].isin([1, 2])
    x["activity"] = total.where(known)
    ok = d.DR1DRSTZ == 1
    for name, col in zip(DIET, ["KCAL", "PROT", "CARB", "SUGR", "FIBE", "SFAT", "SODI"]):
        x[name] = d["DR1T" + col].where(ok)
    x["diabetes"] = d.DIQ010.map({1: 1, 2: 0})
    q = d[["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]]
    x["cvd"] = np.where((q == 1).any(axis=1), 1, np.where((q == 2).all(axis=1), 0, np.nan))
    return x

def models(seed):
    return {
        "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=2000)),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(300, min_samples_leaf=10, random_state=seed, n_jobs=-1)),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.03, subsample=.9, random_state=seed),
    }

def main():
    x, res = load(), {}
    for target in ["diabetes", "cvd"]:
        d = x[x[target].notna()]
        y = d[target].astype(int)
        print(f"\n{target}: n={len(d)}, positive={y.mean():.1%}")
        scores = {}
        for seed in range(5):
            tr, te = train_test_split(d.index, test_size=.2, stratify=y, random_state=seed)
            for s, cols in SETS.items():
                for m, model in models(seed).items():
                    p = model.fit(d.loc[tr, cols], y[tr]).predict_proba(d.loc[te, cols])[:, 1]
                    scores.setdefault((s, m), []).append((roc_auc_score(y[te], p), average_precision_score(y[te], p)))
        res[target] = {"n": len(d), "positive": round(float(y.mean()), 4), "results": {}}
        for (s, m), v in scores.items():
            a = np.array(v)
            res[target]["results"].setdefault(s, {})[m] = {
                "auc": round(a[:, 0].mean(), 4), "auc_sd": round(a[:, 0].std(), 4),
                "pr_auc": round(a[:, 1].mean(), 4), "pr_auc_sd": round(a[:, 1].std(), 4)}
            print(f"  {s:30s} {m:20s} AUC {a[:,0].mean():.3f}+/-{a[:,0].std():.3f}  PR {a[:,1].mean():.3f}")
        for m in models(0):
            diff = np.array(scores["clinical+lifestyle+diet", m])[:, 0] - np.array(scores["clinical+lifestyle", m])[:, 0]
            res[target].setdefault("diet_auc_gain", {})[m] = [round(diff.mean(), 4), round(diff.std(), 4)]
            print(f"  diet gain {m}: {diff.mean():+.4f} +/- {diff.std():.4f}")
    OUT.write_text(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
