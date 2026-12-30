"""Food-to-nutrition from the Indian Nutrient Databank (INDB).

The proposal's seven diet features: calories, carbohydrates, protein, fat, fibre, sugar, sodium.
INDB values are per 100 g. The INDB file is not shipped with the project (licence not cleared):
put it at data/food/indb/**/INDB.xlsx (the same file build_food_mapping.py uses).
"""
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
INDB_DIR = BASE / "data" / "food" / "indb"
INDB_PATH = None  # tests can point this at a small file

# key, label, INDB column (None = find a column with 'sodium' in its name)
NUTRIENTS = [("energy", "Calories (kcal)", "energy_kcal"), ("carb", "Carbohydrates (g)", "carb_g"),
             ("protein", "Protein (g)", "protein_g"), ("fat", "Fat (g)", "fat_g"),
             ("fibre", "Fibre (g)", "fibre_g"), ("sugar", "Sugar, free (g)", "freesugar_g"),
             ("sodium", "Sodium (mg)", None)]
MAX_GRAMS = 2000
_cache = {}


class DietUnavailable(Exception):
    pass


def find_file():
    if INDB_PATH:
        return Path(INDB_PATH) if Path(INDB_PATH).exists() else None
    hits = sorted(INDB_DIR.glob("**/INDB.xlsx")) if INDB_DIR.exists() else []
    return hits[0] if hits else None


def available():
    return find_file() is not None


# Foods missing from INDB, per 100 g.
# Chicken burger: takeaway, UK CoFID figures via patient.info (free sugar not given)
EXTRA_FOODS = [
    {"food_name": "Chicken burger", "energy_kcal": 235, "carb_g": 23, "protein_g": 13,
     "fat_g": 11, "fibre_g": 1.3, "sodium": 560},
]


def _table():
    path = find_file()
    if path is None:
        raise DietUnavailable("The INDB food table is not in this copy of the project "
                              "(data/food/indb/.../INDB.xlsx), so food lookup is switched off.")
    key = str(path)
    if key in _cache:
        return _cache[key]
    import pandas as pd
    df = pd.read_excel(path)
    if "food_name" not in df.columns:
        raise DietUnavailable("INDB.xlsx has no food_name column.")
    df = df[df["food_name"].notna()].copy()
    df["food_name"] = df["food_name"].astype(str).str.strip()
    sod = next((c for c in df.columns if "sodium" in str(c).lower()), "sodium_mg")
    more = pd.DataFrame(EXTRA_FOODS).rename(columns={"sodium": sod})
    df = pd.concat([df, more], ignore_index=True)
    cols = {}
    for k, _label, col in NUTRIENTS:
        if col is None:
            col = next((c for c in df.columns if "sodium" in str(c).lower()), None)
        cols[k] = col if col in df.columns else None
    names = df["food_name"].str.lower()
    _cache[key] = (df, cols, names)
    return _cache[key]


def search(q, limit=15):
    q = (q or "").strip().lower()
    if len(q) < 2:
        return []
    df, _cols, names = _table()
    hits = sorted(set(df.loc[names.str.contains(q, regex=False), "food_name"]), key=lambda n: (len(n), n))
    return hits[:limit]


def nutrients(name, grams):
    """Nutrition of `grams` of the named food: {key: value or None when INDB has no column/value}."""
    df, cols, _ = _table()
    rows = df[df["food_name"] == name]
    if rows.empty:
        raise KeyError(name)
    row, out = rows.iloc[0], {}
    for k, _label, _c in NUTRIENTS:
        col = cols[k]
        v = None if col is None else row[col]
        out[k] = None if v is None or v != v else round(float(v) * grams / 100, 1)
    return out


def summarise(items):
    """items: [{'name','grams'}] -> (rows with nutrients, totals, keys with missing data)."""
    rows, totals, missing = [], {k: 0.0 for k, _, _ in NUTRIENTS}, set()
    for it in items:
        n = nutrients(it["name"], it["grams"])
        rows.append({**it, "n": n})
        for k, v in n.items():
            if v is None:
                missing.add(k)
            else:
                totals[k] += v
    totals = {k: (None if (k in missing and not rows) else round(v, 1)) for k, v in totals.items()}
    if rows:
        for k in list(totals):
            if all(r["n"][k] is None for r in rows):
                totals[k] = None
    return rows, totals, sorted(missing)
