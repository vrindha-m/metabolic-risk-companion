import pytest

from risk import food


def test_clean_name():
    assert food.clean_name("Kadai_paneer") == "Kadai paneer"
    assert food.clean_name("Dosa") == "Dosa"


def test_nutrition_table_missing_file(tmp_path):
    assert food.nutrition_table(tmp_path / "nope.csv") == {}


def test_nutrition_table_match_and_no_match(tmp_path):
    f = tmp_path / "n.csv"
    f.write_text("class,n_matches,energy_kcal,carb_g,protein_g,fat_g,freesugar_g,fibre_g\n"
                 "Idli,3,120.5,25,4,0.5,0.1,1.2\n"
                 "Jalebi,0,,,,,,\n")
    t = food.nutrition_table(f)
    assert ("Energy (kcal)", "120.5") in t["Idli"]
    assert t["Jalebi"] is None


def test_predict_without_model_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(food, "MODEL_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(food, "CLASSES_PATH", tmp_path / "missing.json")
    food._cache.clear()
    with pytest.raises(food.FoodUnavailable):
        food.predict(b"not an image")


def test_predict_rejects_huge_upload():
    with pytest.raises(food.BadImage):
        food.predict(b"0" * (food.MAX_BYTES + 1))
