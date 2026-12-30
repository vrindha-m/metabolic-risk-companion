"""Proposal protocol: stratified 80/20 held-out test set, 5-fold stratified CV on the 80% training part,
repeated for 5 seeds. Logistic Regression, Random Forest and XGBoost (the three models in the proposal).
Reports mean +/- SD over seeds. (TabM, MTL and the ensemble are not repeated here: they are in Stage 3.)
Run from the project root:  python -m src.models.evaluate_holdout
"""
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.data.clinical import load_diabetes, load_heart

SEEDS = (0, 1, 2, 3, 4)
SCORING = ["accuracy", "f1", "roc_auc"]


def models(seed, n_estimators=300):
    return {"Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
            "Random Forest": RandomForestClassifier(n_estimators=n_estimators, random_state=seed),
            "XGBoost": XGBClassifier(n_estimators=n_estimators, max_depth=3, learning_rate=0.05, subsample=0.9,
                                     eval_metric="logloss", random_state=seed)}


def run(X, y, seeds=SEEDS, n_estimators=300):
    res = {}
    for seed in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for name, model in models(seed, n_estimators).items():
            pipe = make_pipeline(StandardScaler(), model)
            r = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=SCORING)
            pipe.fit(Xtr, ytr)
            p = pipe.predict_proba(Xte)[:, 1]
            test = {"accuracy": accuracy_score(yte, p > .5), "f1": f1_score(yte, p > .5),
                    "roc_auc": roc_auc_score(yte, p)}
            d = res.setdefault(name, {"cv": {m: [] for m in SCORING}, "test": {m: [] for m in SCORING}})
            for m in SCORING:
                d["cv"][m].append(float(np.mean(r[f"test_{m}"])))
                d["test"][m].append(float(test[m]))
    return {n: {part: {m: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4)
                           if len(v) > 1 else 0.0} for m, v in d[part].items()} for part in d}
            for n, d in res.items()}


def main():
    heart, diab = load_heart(), load_diabetes()
    out = {"CVD": run(heart.drop(columns="target"), heart["target"].values),
           "Diabetes": run(diab.drop(columns="Outcome"), diab["Outcome"].values),
           "protocol": "stratified 80/20 hold-out, 5-fold stratified CV on the training part, seeds " + str(list(SEEDS))}
    for dis in ("CVD", "Diabetes"):
        print(f"\n{dis} (held-out test, mean +/- SD over {len(SEEDS)} seeds)")
        for name, d in out[dis].items():
            t = d["test"]
            print(f"  {name:20s} acc {t['accuracy']['mean']:.3f}+/-{t['accuracy']['sd']:.3f}  "
                  f"F1 {t['f1']['mean']:.3f}+/-{t['f1']['sd']:.3f}  AUC {t['roc_auc']['mean']:.3f}+/-{t['roc_auc']['sd']:.3f}")
    json.dump(out, open("data/processed/holdout_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
