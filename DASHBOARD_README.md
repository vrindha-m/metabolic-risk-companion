# Dashboard (Stage 5d)

Put these files in the project root (same folder as `src`, `data`, `requirements.txt`):

    manage.py
    dashboard_site/
    risk/

Run:

    pip install django
    python manage.py runserver

Open http://127.0.0.1:8000/

What it does
- Trains the Stage 2/4 XGBoost models from `data/raw/heart.csv` and `data/raw/diabetes.csv` on first load (a few seconds).
- Heart label is auto-corrected if inverted (disease should be about 45 percent of rows).
- Diabetes zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI are treated as missing.
- Shows CVD %, diabetes %, comorbidity score, SHAP reasons, metabolic syndrome checks, plain-language summary.
- Three views: Individual, Clinician, Employer / Insurer.
- Comorbidity formula: 0.30 p_cvd + 0.30 p_dia + 0.25 p_cvd p_dia + 0.15 burden.
  Level cutoffs (low below 0.30, moderate below 0.60, else high) are set in `risk/ml.py` (`comorbidity_score`).
