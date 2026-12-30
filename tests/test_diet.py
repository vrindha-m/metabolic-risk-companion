import pandas as pd
import pytest

from risk import diet


@pytest.fixture()
def indb(tmp_path):
    f = tmp_path / "INDB.xlsx"
    pd.DataFrame({"food_code": ["A1", "A2", "A3"],
                  "food_name": ["Idli", "Idli sambar", "Dal tadka"],
                  "energy_kcal": [130.0, 110.0, 150.0], "carb_g": [28.0, 20.0, 18.0],
                  "protein_g": [4.0, 5.0, 8.0], "fat_g": [0.5, 2.0, 5.0], "fibre_g": [1.0, 3.0, 4.0],
                  "freesugar_g": [0.2, 1.0, 0.5], "sodium_mg": [200.0, 400.0, 300.0]}).to_excel(f, index=False)
    old = diet.INDB_PATH
    diet.INDB_PATH = f
    diet._cache.clear()
    yield f
    diet.INDB_PATH = old
    diet._cache.clear()


def test_search_and_scale(indb):
    assert diet.search("idl") == ["Idli", "Idli sambar"]
    assert diet.search("i") == []
    n = diet.nutrients("Idli", 200)
    assert n["energy"] == 260.0 and n["sodium"] == 400.0 and n["sugar"] == 0.4


def test_unknown_food(indb):
    with pytest.raises(KeyError):
        diet.nutrients("Pizza", 100)


def test_totals(indb):
    rows, totals, missing = diet.summarise([{"name": "Idli", "grams": 100}, {"name": "Dal tadka", "grams": 200}])
    assert totals["energy"] == 430.0 and totals["fibre"] == 9.0 and totals["sodium"] == 800.0 and missing == []


def test_missing_sodium_column(tmp_path):
    f = tmp_path / "INDB.xlsx"
    pd.DataFrame({"food_name": ["Idli"], "energy_kcal": [130.0], "carb_g": [28.0], "protein_g": [4.0],
                  "fat_g": [0.5], "fibre_g": [1.0], "freesugar_g": [0.2]}).to_excel(f, index=False)
    old = diet.INDB_PATH
    diet.INDB_PATH = f
    diet._cache.clear()
    try:
        _rows, totals, missing = diet.summarise([{"name": "Idli", "grams": 100}])
        assert totals["sodium"] is None and "sodium" in missing and totals["energy"] == 130.0
    finally:
        diet.INDB_PATH = old
        diet._cache.clear()


def test_unavailable_when_no_file(tmp_path):
    old = diet.INDB_PATH
    diet.INDB_PATH = tmp_path / "none.xlsx"
    diet._cache.clear()
    try:
        assert not diet.available()
        with pytest.raises(diet.DietUnavailable):
            diet.search("idli")
    finally:
        diet.INDB_PATH = old
