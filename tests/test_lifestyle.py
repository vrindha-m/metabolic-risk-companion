from risk import lifestyle


def titles(r):
    return [i["title"] for i in r["items"]]


def test_smoker_low_activity_prediabetes():
    r = lifestyle.advice({"smoking": "current", "alcohol": "regular", "activity": 60, "hba1c": 6.0,
                          "hypertension": True, "heart_disease": False})
    assert titles(r) == ["Smoking", "Alcohol", "Activity", "HbA1c", "History of high blood pressure"]
    assert not r["see_doctor"]


def test_hba1c_diabetes_range_says_see_doctor():
    r = lifestyle.advice({"hba1c": 7.2})
    assert r["see_doctor"] and r["items"][0]["urgent"]


def test_healthy_answers_are_positive():
    r = lifestyle.advice({"smoking": "former", "activity": 200, "hba1c": 5.2})
    assert not r["see_doctor"] and all(not i["urgent"] for i in r["items"])


def test_diet_totals_trigger_tips():
    r = lifestyle.advice({}, {"energy": 2500, "sodium": 3100, "sugar": 70, "fibre": 12})
    assert titles(r) == ["Salt in today's food", "Sugar in today's food", "Fibre in today's food"]


def test_no_food_no_diet_tips():
    assert lifestyle.advice({}, None)["items"] == []
    assert lifestyle.advice({}, {"energy": 0, "sodium": 5000})["items"] == []
