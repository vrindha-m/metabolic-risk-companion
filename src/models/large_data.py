"""Same three models on the large datasets: 80/20 stratified held-out test, 5 seeds."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

def heart():
    d = pd.read_csv("data/raw/cardio_train.csv", sep=";").drop(columns="id")
    d["age"] = d["age"] / 365.25
    d["bmi"] = d.weight / (d.height / 100) ** 2
    ok = (d.height.between(120, 220) & d.weight.between(30, 200) & d.ap_hi.between(80, 250)
          & d.ap_lo.between(40, 150) & d.bmi.between(15, 60))
    d = d[ok]
    return d.drop(columns="cardio"), d.cardio

def diabetes():
    d = pd.read_csv("data/raw/diabetes_prediction_dataset.csv").drop_duplicates()
    X = pd.get_dummies(d.drop(columns="diabetes"), columns=["gender", "smoking_history"], dtype=int)
    return X, d.diabetes

res = {}
for name, load in [("heart", heart), ("diabetes", diabetes)]:
    X, y = load()
    print(f"\n{name}: n={len(y)}, positive={y.mean():.1%}")
    res[name] = {"n": len(y), "positive": round(float(y.mean()), 4)}
    scores = {}
    for seed in range(5):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
        models = {
            "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "Random Forest": RandomForestClassifier(200, min_samples_leaf=20, random_state=seed, n_jobs=-1),
            "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05, random_state=seed)}
        for m, model in models.items():
            p = model.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            scores.setdefault(m, []).append((accuracy_score(yte, p >= .5), f1_score(yte, p >= .5), roc_auc_score(yte, p)))
    for m, v in scores.items():
        a = np.array(v)
        res[name][m] = {k: [round(a[:, i].mean(), 4), round(a[:, i].std(), 4)] for i, k in enumerate(["accuracy", "f1", "auc"])}
        print(f"  {m:20s} acc {a[:,0].mean():.3f}  F1 {a[:,1].mean():.3f}  AUC {a[:,2].mean():.3f}+/-{a[:,2].std():.3f}")
Path("data/processed/large_data_results.json").write_text(json.dumps(res, indent=2))
