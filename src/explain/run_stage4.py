"""Run:  python -m src.explain.run_stage4"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data.clinical import load_heart, load_diabetes
from src.explain.shap_analysis import (fit_xgb, shap_values, importance,
                                       overlap_report, patient_drivers)
from src.scoring.comorbidity import comorbidity_score, metabolic_syndrome_burden

OUT = "data/processed"


def main():
    h, d = load_heart(), load_diabetes()
    Xh, yh = h.drop(columns="target"), h["target"]
    Xd, yd = d.drop(columns="Outcome"), d["Outcome"]
    mh, md = fit_xgb(Xh, yh), fit_xgb(Xd, yd)
    svh, svd = shap_values(mh, Xh), shap_values(md, Xd)
    ih, id_ = importance(svh, Xh), importance(svd, Xd)

    rep = overlap_report(ih, id_)
    print("Top CVD features     :", rep["top_features"]["cvd"])
    print("Top diabetes features:", rep["top_features"]["diabetes"])
    for r in rep["concepts"]:
        print(r)
    print("Shared-concept share of importance:", rep["shared_concepts_share_of_total_importance"])

    # plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ih.sort_values().tail(8).plot.barh(ax=ax[0], color="#c0392b"); ax[0].set_title("CVD: mean |SHAP| share")
    id_.sort_values().tail(8).plot.barh(ax=ax[1], color="#2874a6"); ax[1].set_title("Diabetes: mean |SHAP| share")
    plt.tight_layout(); plt.savefig(f"{OUT}/figures/shap_importance.png", dpi=150); plt.close()

    # example patient-level explanations + comorbidity score
    ex = {"cvd_drivers": patient_drivers(mh, Xh.iloc[[0]]),
          "diabetes_drivers": patient_drivers(md, Xd.iloc[[0]])}
    print("Example drivers:", json.dumps(ex, indent=1))
    demo = []
    for name, pc, pd_, rec in [
        ("low-risk example", 0.10, 0.08, {"sbp": 118, "glucose": 90, "bmi": 22}),
        ("moderate example", 0.45, 0.40, {"sbp": 135, "glucose": 108, "bmi": 28}),
        ("high-risk example", 0.85, 0.80, {"sbp": 150, "dbp": 92, "glucose": 140, "bmi": 33, "triglycerides": 210}),
    ]:
        res = comorbidity_score(pc, pd_, metabolic_syndrome_burden(rec))
        demo.append({"case": name, **res}); print(name, res)

    json.dump({"overlap": rep, "example_drivers": ex, "comorbidity_demo": demo},
              open(f"{OUT}/stage4_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
