from src.data.clinical import load_heart
from src.models.evaluate_holdout import run


def test_holdout_runs_and_reports_mean_sd():
    h = load_heart()
    out = run(h.drop(columns="target"), h["target"].values, seeds=(0, 1), n_estimators=20)
    assert set(out) == {"Logistic Regression", "Random Forest", "XGBoost"}
    t = out["Logistic Regression"]["test"]["roc_auc"]
    assert t["mean"] > 0.75 and t["sd"] >= 0
