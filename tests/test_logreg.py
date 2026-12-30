from src.data.clinical import load_diabetes, load_heart
from src.models.logreg import pooled_cv


def test_logreg_beats_chance_on_both_datasets():
    h, d = load_heart(), load_diabetes()
    m1 = pooled_cv(h.drop(columns="target"), h["target"].values)
    m2 = pooled_cv(d.drop(columns="Outcome"), d["Outcome"].values)
    assert set(m1) == {"accuracy", "f1", "roc_auc"}
    assert m1["roc_auc"] > 0.8 and m2["roc_auc"] > 0.7
