from risk import scan


def vals(rows):
    return {k: v["value"] for k, v in scan.parse_lines(rows).items()}


def test_basic_report():
    v = vals(["Age / Sex : 45 Y / M", "Blood Pressure 138/88 mmHg",
              "Glucose - Fasting (Hexokinase) 112.0 mg/dL 70 - 100",
              "Total Cholesterol 214 mg/dL < 200", "HDL Cholesterol 38 mg/dL 40-60",
              "LDL Cholesterol 140", "Triglycerides 188 mg/dL"])
    assert v["age"] == 45 and v["sex"] == 1
    assert (v["sbp"], v["dbp"]) == (138, 88)
    assert v["glucose_fasting"] == 112 and v["chol"] == 214 and v["hdl"] == 38 and v["tg"] == 188


def test_ratio_hba1c_and_ldl_are_ignored():
    v = vals(["Cholesterol/HDL Ratio 5.6", "LDL Cholesterol 140", "HbA1c 6.1 %", "Urine Glucose 0"])
    assert v == {}


def test_mmol_converted():
    v = vals(["Fasting blood sugar 5.6 mmol/L", "Total cholesterol 5.2 mmol/L"])
    assert round(v["glucose_fasting"]) == 101 and round(v["chol"]) == 201


def test_bmi_from_height_weight():
    v = vals(["Height 170 cm", "Weight 82 kg"])
    assert v["bmi"] == 28.4


def test_out_of_range_ignored():
    assert "age" not in vals(["Age: 250"])
    assert "chol" not in vals(["Total Cholesterol 9000"])


def test_form_values_fasting_and_post():
    f = scan.parse_lines(["Fasting glucose 130", "Post prandial glucose 190", "Age 50", "Gender Female"])
    out, notes = scan.form_values(f)
    assert out["h_fbs"] == "1" and out["d_Glucose"] == "190" and out["h_sex"] == "0"
    assert out["h_age"] == out["d_Age"] == "50" and notes == []


def test_form_values_fasting_only_adds_note():
    out, notes = scan.form_values(scan.parse_lines(["Fasting glucose 95"]))
    assert out["h_fbs"] == "0" and out["d_Glucose"] == "95" and notes


def test_group_rows_joins_words_left_to_right():
    boxes = [(100, 300, 20, "112"), (101, 10, 20, "Glucose"), (160, 10, 20, "Age 45")]
    assert scan.group_rows(boxes) == ["Glucose 112", "Age 45"]


def test_empty_report():
    assert scan.parse_lines(["Patient Name Ravi", "Date 12/12/2026"]) == {}


def test_ocr_without_spaces():
    v = vals(["BloodPressure:138/88mmHg Height: 170 cm", "Glucose-PostPrandial 165 mg/dL", "HbAlc 6.1 %",
              "Glucose-Fasting 112.0"])
    assert (v["sbp"], v["dbp"]) == (138, 88)
    assert v["glucose_pp"] == 165 and v["glucose_fasting"] == 112
