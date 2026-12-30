"""Lifestyle and diet guidance from a short questionnaire (proposal: smoking, alcohol, activity,
HbA1c, history) plus the day's logged food. General advice only; these answers are NOT inputs to
the risk models because the training datasets contain no lifestyle or diet data."""

SMOKING = ("never", "former", "current")
ALCOHOL = ("none", "occasional", "regular")


def advice(ans, totals=None):
    """ans: smoking, alcohol, activity (min/week), hba1c, hypertension (bool), heart_disease (bool).
    totals: nutrition totals dict (energy, fibre, sugar, sodium...) or None.
    Returns {'items': [{'title','text','urgent'}], 'see_doctor': bool}."""
    items, see = [], False

    def add(title, text, urgent=False):
        nonlocal see
        items.append({"title": title, "text": text, "urgent": urgent})
        see = see or urgent

    s = ans.get("smoking")
    if s == "current":
        add("Smoking", "Stopping smoking is the biggest single step for your heart and blood sugar. "
            "Ask a doctor about quit support.")
    elif s == "former":
        add("Smoking", "Good: staying smoke-free keeps your risk falling.")
    a = ans.get("alcohol")
    if a == "regular":
        add("Alcohol", "Cut down. Regular drinking raises blood pressure and triglycerides.")
    act = ans.get("activity")
    if act is not None:
        if act < 150:
            add("Activity", f"About {act:g} minutes a week. Build up to 150 minutes of brisk walking, cycling or "
                "similar. Start with 10 minutes a day.")
        else:
            add("Activity", f"About {act:g} minutes a week meets the 150 minute target. Keep it up.")
    h = ans.get("hba1c")
    if h is not None:
        if h >= 6.5:
            add("HbA1c", f"HbA1c {h:g}% is in the range used for diabetes. Only a doctor can confirm this, "
                "so please see one soon.", urgent=True)
        elif h >= 5.7:
            add("HbA1c", f"HbA1c {h:g}% is in the prediabetes range (5.7 to 6.4%). Food and activity changes can "
                "bring it down. Ask a doctor for a check-up.")
        else:
            add("HbA1c", f"HbA1c {h:g}% is below 5.7%, the normal range.")
    if ans.get("hypertension"):
        add("History of high blood pressure", "Keep salt low, check your blood pressure regularly, and follow "
            "the treatment your doctor gave you.")
    if ans.get("heart_disease"):
        add("History of heart disease", "Follow your cardiologist's plan and do not change medicines on your own. "
            "This tool does not replace that care.")

    if totals and totals.get("energy"):
        sodium, sugar, fibre = totals.get("sodium"), totals.get("sugar"), totals.get("fibre")
        if sodium is not None and sodium > 2000:
            add("Salt in today's food", f"{sodium:g} mg sodium is above the 2000 mg a day (about 5 g salt) WHO "
                "limit. Cut pickles, papad, packed snacks and added salt.")
        if sugar is not None and sugar > 50:
            add("Sugar in today's food", f"{sugar:g} g free sugar is above 50 g a day. WHO suggests under 50 g, "
                "and under 25 g is better.")
        if fibre is not None and fibre < 25:
            add("Fibre in today's food", f"{fibre:g} g fibre is under 25 g. Add whole grains, millets, dal, "
                "vegetables and fruit.")
    return {"items": items, "see_doctor": see}
