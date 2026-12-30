"""Comorbidity score = weighted mix of CVD risk, diabetes risk, their
interaction, and metabolic-syndrome burden. All terms lie in [0, 1] and the
weights sum to 1, so the score is also in [0, 1].

NOTE: weights are design parameters (not learned) - tune with clinician input.
"""
W = {"cvd": 0.30, "dia": 0.30, "interaction": 0.25, "mets": 0.15}


def metabolic_syndrome_burden(r):
    """Fraction of available NCEP ATP-III style criteria that are met.
    r: dict with any of sbp, dbp, glucose (mg/dl), triglycerides, hdl, bmi, sex
    (sex: 1 male, 0 female). Missing fields are skipped, not counted as normal.
    BMI >= 30 is used as a proxy for central obesity (no waist data)."""
    checks = []
    if "sbp" in r or "dbp" in r:
        checks.append(r.get("sbp", 0) >= 130 or r.get("dbp", 0) >= 85)
    if "glucose" in r:
        checks.append(r["glucose"] >= 100)
    if "triglycerides" in r:
        checks.append(r["triglycerides"] >= 150)
    if "hdl" in r:
        checks.append(r["hdl"] < (40 if r.get("sex", 1) == 1 else 50))
    if "bmi" in r:
        checks.append(r["bmi"] >= 30)
    return sum(checks) / len(checks) if checks else 0.0


def comorbidity_score(p_cvd, p_dia, mets_burden, weights=W):
    s = (weights["cvd"] * p_cvd + weights["dia"] * p_dia
         + weights["interaction"] * p_cvd * p_dia + weights["mets"] * mets_burden)
    level = "low" if s < 0.25 else "moderate" if s < 0.5 else "high"
    return {"score": round(float(s), 3), "level": level,
            "components": {"cvd": p_cvd, "dia": p_dia,
                           "interaction": round(p_cvd * p_dia, 3), "mets": round(mets_burden, 3)}}
