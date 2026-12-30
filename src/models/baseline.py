"""Stage 2: baseline Logistic Regression + RF + XGBoost + soft-voting, 5-fold stratified CV.
Run from project root:  python -m src.models.baseline
"""
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.data.clinical import load_heart, load_diabetes

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_models(seed=42):
    rf = RandomForestClassifier(n_estimators=300, random_state=seed)
    xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                        subsample=0.9, eval_metric="logloss", random_state=seed)
    vote = VotingClassifier([("rf", rf), ("xgb", xgb)], voting="soft")
    lr = LogisticRegression(max_iter=1000, random_state=seed)
    return {"LogisticRegression": lr, "RandomForest": rf, "XGBoost": xgb, "SoftVoting(RF+XGB)": vote}


def evaluate(X, y, name, seed=42):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    out = {}
    for mname, model in build_models(seed).items():
        pipe = make_pipeline(StandardScaler(), model)
        r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING)
        out[mname] = {m: round(float(np.mean(r[f"test_{m}"])), 4) for m in SCORING}
        print(f"[{name}] {mname}: " + " ".join(f"{k}={v}" for k, v in out[mname].items()))
    return out


def main():
    results = {}
    h = load_heart()
    results["CVD (heart.csv)"] = evaluate(h.drop(columns="target"), h["target"], "CVD")
    d = load_diabetes()
    results["Diabetes (Pima)"] = evaluate(d.drop(columns="Outcome"), d["Outcome"], "Diabetes")
    with open("data/processed/baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
