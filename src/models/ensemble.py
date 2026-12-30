"""Stage 3: RF + XGBoost + TabM + MTL, soft-voted per disease, 5-fold CV.
Run:  python -m src.models.ensemble
"""
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from src.data.clinical import load_heart, load_diabetes
from src.models.deep import (build_union_frame, UnionScaler, fit_predict_tabm,
                             fit_mtl, predict_mtl)


def metrics(y, p):
    return {"accuracy": accuracy_score(y, p > .5), "f1": f1_score(y, p > .5),
            "roc_auc": roc_auc_score(y, p)}


def main(seed=42):
    heart, diab = load_heart(), load_diabetes()
    Xh, yh = heart.drop(columns="target"), heart["target"].values
    Xd, yd = diab.drop(columns="Outcome"), diab["Outcome"].values
    union, yc_u, yd_u = build_union_frame(heart, diab)
    n_h = len(heart)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    names = ["RandomForest", "XGBoost", "TabM", "MTL", "Ensemble(all4)"]
    store = {"CVD": {n: ([], []) for n in names}, "Diabetes": {n: ([], []) for n in names}}

    folds_h = list(cv.split(Xh, yh))
    folds_d = list(cv.split(Xd, yd))
    for (tr_h, te_h), (tr_d, te_d) in zip(folds_h, folds_d):
        # MTL: train on union of both training folds, partial labels masked
        tr_rows = np.r_[tr_h, n_h + tr_d]
        sc = UnionScaler().fit(union.iloc[tr_rows])
        mtl = fit_mtl(sc.transform(union.iloc[tr_rows]), yc_u[tr_rows], yd_u[tr_rows], seed=seed)
        p_mtl_cvd, _ = predict_mtl(mtl, sc.transform(union.iloc[te_h]))
        _, p_mtl_dia = predict_mtl(mtl, sc.transform(union.iloc[n_h + te_d]))

        for dis, X, y, tr, te, p_mtl in [("CVD", Xh, yh, tr_h, te_h, p_mtl_cvd),
                                         ("Diabetes", Xd, yd, tr_d, te_d, p_mtl_dia)]:
            ss = StandardScaler().fit(X.iloc[tr])
            Xtr, Xte = ss.transform(X.iloc[tr]), ss.transform(X.iloc[te])
            rf = RandomForestClassifier(300, random_state=seed).fit(Xtr, y[tr])
            xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05,
                                subsample=.9, eval_metric="logloss",
                                random_state=seed).fit(Xtr, y[tr])
            preds = {"RandomForest": rf.predict_proba(Xte)[:, 1],
                     "XGBoost": xgb.predict_proba(Xte)[:, 1],
                     "TabM": fit_predict_tabm(Xtr, y[tr], Xte, seed=seed),
                     "MTL": p_mtl}
            preds["Ensemble(all4)"] = np.mean(list(preds.values()), axis=0)
            for n, p in preds.items():
                store[dis][n][0].append(y[te]); store[dis][n][1].append(p)

    out = {}
    for dis in store:
        out[dis] = {}
        for n in names:
            y = np.concatenate(store[dis][n][0]); p = np.concatenate(store[dis][n][1])
            out[dis][n] = {k: round(float(v), 4) for k, v in metrics(y, p).items()}
            print(dis, n, out[dis][n])
    json.dump(out, open("data/processed/stage3_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
