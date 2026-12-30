"""Plain-language preventive tips built from a person's own numbers.

General lifestyle advice only (not a diagnosis, no medicines). A tip appears when a value
crosses a common screening limit; it is marked when the same factor is also one of the
top SHAP reasons raising this person's risk.
"""


def _ok(v):
    return v is not None and v == v  # not None and not NaN


def suggest(vals, up_features=(), level="low"):
    """vals: dict of sbp, dbp, glucose, bmi, chol, tg, hdl, sex (NaN/None when unknown).
    up_features: model feature names that SHAP says raise this person's risk."""
    up = set(up_features)
    g = lambda k: vals.get(k)
    tips = []
    see_doctor = level == "high"

    def add(title, why, actions, shap_names, urgent=False):
        nonlocal see_doctor
        tips.append({"title": title, "why": why, "actions": actions, "urgent": urgent,
                     "from_shap": bool(up & set(shap_names))})
        see_doctor = see_doctor or urgent

    sbp, dbp = g("sbp"), g("dbp")
    high_bp = (_ok(sbp) and sbp >= 130) or (_ok(dbp) and dbp >= 85)
    if high_bp:
        shown = "/".join(f"{v:g}" for v in (sbp, dbp) if _ok(v))
        urgent = (_ok(sbp) and sbp >= 180) or (_ok(dbp) and dbp >= 120)
        add("Blood pressure", f"{shown} mmHg is above the 130/85 screening limit.",
            ["Keep salt under about 5 g (one level teaspoon) a day: go easy on pickles, papad, chips and packed food.",
             "Add potassium-rich foods: banana, leafy vegetables, beans, coconut water.",
             "Walk briskly for 30 minutes on most days.",
             "Check your blood pressure regularly and note the readings."], ["trestbps", "BloodPressure"], urgent)

    glu = g("glucose")
    if _ok(glu) and glu >= 100:
        add("Blood sugar", f"Glucose {glu:g} mg/dl is at or above 100.",
            ["Cut sugary drinks, sweets and bakery snacks.",
             "Swap white rice and maida for millets, ragi, brown rice or whole wheat, and add dal and vegetables to each meal.",
             "Walk 10 to 15 minutes after meals.",
             "Ask a doctor for a fasting glucose or HbA1c test."], ["Glucose", "fbs"], urgent=glu >= 200)

    bmi = g("bmi")
    if _ok(bmi) and bmi >= 25:
        add("Weight", f"BMI {bmi:g} is 25 or above.",
            ["Even a 5 to 7 percent weight loss lowers diabetes and heart risk. Aim for slow, steady loss.",
             "Use smaller portions and cut deep-fried food and sugary drinks.",
             "Build up to 150 minutes of moderate activity a week."], ["BMI"])

    chol = g("chol")
    if _ok(chol) and chol >= 200:
        add("Cholesterol", f"Total cholesterol {chol:g} mg/dl is 200 or above.",
            ["Use less ghee, butter and deep-fried food. Avoid vanaspati and trans fats in bakery items.",
             "Eat more oats, nuts, beans, vegetables and fish.",
             "Get a full lipid profile checked."], ["chol"], urgent=chol >= 300)

    tg = g("tg")
    if _ok(tg) and tg >= 150:
        add("Triglycerides", f"{tg:g} mg/dl is 150 or above.",
            ["Cut sugar, refined carbohydrates and alcohol.", "Eat more fibre and fish, and walk daily."], [])

    hdl = g("hdl")
    if _ok(hdl):
        cut = 50 if (_ok(g("sex")) and g("sex") == 0) else 40
        if hdl < cut:
            add("HDL (good cholesterol)", f"HDL {hdl:g} mg/dl is below {cut}.",
                ["Regular exercise raises HDL.", "Do not smoke.",
                 "Choose healthy fats such as nuts and groundnut or mustard oil in small amounts."], [])

    general = ["Be active: about 150 minutes of brisk walking, cycling or similar each week.",
               "Do not smoke, and keep alcohol low.",
               "Sleep 7 to 8 hours and manage stress."]
    return {"tips": tips, "general": general, "see_doctor": see_doctor}
