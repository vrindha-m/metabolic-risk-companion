"""Page for the NHANES model that takes diet, lifestyle and HbA1c as inputs."""
from functools import lru_cache

from django.shortcuts import render

FIELDS = [("age", "Age (years)"), ("male", "Sex (1 = male, 0 = female)"), ("bmi", "BMI"),
          ("waist", "Waist (cm)"), ("sbp", "Systolic BP"), ("dbp", "Diastolic BP"),
          ("chol", "Total cholesterol (mg/dl)"), ("hdl", "HDL (mg/dl)"),
          ("smoking", "Smoking (0 never, 1 former, 2 current)"), ("drinks", "Drinks on a drinking day"),
          ("activity", "Activity (minutes a week)"), ("kcal", "Energy (kcal a day)"),
          ("protein", "Protein (g)"), ("carb", "Carbohydrate (g)"), ("sugar", "Sugar (g)"),
          ("fibre", "Fibre (g)"), ("satfat", "Saturated fat (g)"), ("sodium", "Sodium (mg)"),
          ("hba1c", "HbA1c (%)")]


@lru_cache(maxsize=1)
def fitted():
    from src.models import nhanes_ablation as na
    x = na.load()
    cols = na.SETS["clinical+lifestyle+diet+hba1c"]
    models = {}
    for target, title in [("diabetes", "Diabetes"), ("cvd", "Heart disease")]:
        d = x[x[target].notna()]
        models[title] = na.models(0)["Logistic Regression"].fit(d[cols], d[target].astype(int))
    return models, cols, x[cols].median()


def page(request):
    ctx = {"page": "diet_model"}
    try:
        models, cols, median = fitted()
        values = {c: request.GET.get(c, f"{median[c]:.1f}") for c, _ in FIELDS}
        ctx["fields"] = [{"name": c, "label": label, "value": values[c]} for c, label in FIELDS]
        if request.GET:
            import pandas as pd
            row = pd.DataFrame([{c: float(values[c]) for c in cols}])[cols]
            ctx["results"] = [(t, round(float(m.predict_proba(row)[0, 1]) * 100)) for t, m in models.items()]
    except ValueError:
        ctx["error"] = "Enter a number in every box."
    except FileNotFoundError:
        ctx["error"] = "NHANES files are missing from data/raw/nhanes."
    return render(request, "risk/diet_model.html", ctx)
