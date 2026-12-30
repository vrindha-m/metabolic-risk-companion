from src.scoring.comorbidity import comorbidity_score, metabolic_syndrome_burden


def test_bounds_and_monotonic():
    lo = comorbidity_score(0.1, 0.1, 0.0)["score"]
    hi = comorbidity_score(0.9, 0.9, 1.0)["score"]
    assert 0 <= lo < hi <= 1


def test_mets_burden():
    assert metabolic_syndrome_burden({"sbp": 140, "glucose": 110, "bmi": 32}) == 1.0
    assert metabolic_syndrome_burden({"sbp": 110, "glucose": 90, "bmi": 22}) == 0.0
    assert metabolic_syndrome_burden({}) == 0.0
