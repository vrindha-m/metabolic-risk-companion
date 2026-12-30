from risk import guidance

NAN = float("nan")


def titles(g):
    return [t["title"] for t in g["tips"]]


def test_healthy_values_give_only_general_tips():
    g = guidance.suggest({"sbp": 118, "dbp": 76, "glucose": 90, "bmi": 22, "chol": 170, "tg": 100,
                          "hdl": 55, "sex": 1}, level="low")
    assert g["tips"] == [] and g["general"] and not g["see_doctor"]


def test_flags_each_risky_value():
    g = guidance.suggest({"sbp": 138, "dbp": 88, "glucose": 112, "bmi": 28, "chol": 240, "tg": 188,
                          "hdl": 35, "sex": 1}, level="moderate")
    assert titles(g) == ["Blood pressure", "Blood sugar", "Weight", "Cholesterol", "Triglycerides",
                         "HDL (good cholesterol)"]
    assert not g["see_doctor"]


def test_missing_values_are_skipped():
    g = guidance.suggest({"sbp": NAN, "dbp": None, "glucose": NAN, "bmi": None}, level="low")
    assert g["tips"] == []


def test_urgent_values_and_high_level_say_see_doctor():
    assert guidance.suggest({"sbp": 185, "dbp": 100}, level="low")["see_doctor"]
    assert guidance.suggest({"glucose": 230}, level="low")["see_doctor"]
    assert guidance.suggest({}, level="high")["see_doctor"]


def test_shap_marker():
    g = guidance.suggest({"glucose": 140}, up_features={"Glucose"}, level="moderate")
    assert g["tips"][0]["from_shap"] is True
    g = guidance.suggest({"glucose": 140}, up_features={"Age"}, level="moderate")
    assert g["tips"][0]["from_shap"] is False


def test_hdl_cut_depends_on_sex():
    assert titles(guidance.suggest({"hdl": 45, "sex": 0})) == ["HDL (good cholesterol)"]
    assert titles(guidance.suggest({"hdl": 45, "sex": 1})) == []
