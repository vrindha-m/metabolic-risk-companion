"""Logistic Regression (the third model in the Phase I proposal), evaluated exactly like Stage 3:
same 5-fold stratified split (seed 42), scaler fitted on each training fold, predictions pooled
over all test folds, threshold 0.5. Numbers are therefore directly comparable with
data/processed/stage3_results.json.
Run from project root:  python -m src.models.logreg
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from src.data.clinical import load_heart, load_diabetes


def pooled_cv(X, y, seed=42, C=1.0):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    ys, ps = [], []
    for tr, te in cv.split(X, y):
        ss = StandardScaler().fit(X.iloc[tr])
        lr = LogisticRegression(C=C, max_iter=1000, random_state=seed).fit(ss.transform(X.iloc[tr]), y[tr])
        ys.append(y[te])
        ps.append(lr.predict_proba(ss.transform(X.iloc[te]))[:, 1])
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    return {"accuracy": round(float(accuracy_score(y_all, p_all > .5)), 4),
            "f1": round(float(f1_score(y_all, p_all > .5)), 4),
            "roc_auc": round(float(roc_auc_score(y_all, p_all)), 4)}


def main(seed=42):
    heart, diab = load_heart(), load_diabetes()
    out = {"CVD": pooled_cv(heart.drop(columns="target"), heart["target"].values, seed),
           "Diabetes": pooled_cv(diab.drop(columns="Outcome"), diab["Outcome"].values, seed)}
    for dis, m in out.items():
        print(dis, "LogisticRegression", m)
    json.dump(out, open("data/processed/logreg_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
