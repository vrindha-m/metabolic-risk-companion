# Metabolic Risk Companion
Explainable multi-modal ensemble for joint CVD-diabetes comorbidity prediction.

Stages: 1 data+features -> 2 baseline models -> 3 MTL/TabM/ensemble ->
4 SHAP + comorbidity score -> 5 food CNN, LLM summary, Django dashboards.

Run: `pip install -r requirements.txt`, `pytest`, then `python -m src.models.baseline` (Stage 2 baselines; results in data/processed/baseline_results.json)

Stage 3: `python -m src.models.ensemble` (RF + XGBoost + TabM-style + MTL, soft voting;
results in data/processed/stage3_results.json). Needs torch.
Note: MTL uses a masked loss on a union feature space because no public dataset
has both CVD and diabetes labels for the same patient.

Logistic Regression (third model in the proposal): `python -m src.models.logreg` (same 5-fold split and pooled metrics as Stage 3;
results in data/processed/logreg_results.json). It is also in Stage 2: `python -m src.models.baseline`.

Proposal protocol: `python -m src.models.evaluate_holdout` (stratified 80/20 held-out test, 5-fold CV on the training part,
5 seeds, mean +/- SD for Logistic Regression, Random Forest, XGBoost; results in data/processed/holdout_results.json).

Stage 4: `python -m src.explain.run_stage4` (SHAP via XGBoost TreeExplainer, CVD-vs-diabetes
feature overlap, comorbidity score; outputs in data/processed/stage4_results.json and
data/processed/figures/shap_importance.png). Comorbidity weights are design parameters, not learned.
