"""Add "Chicken burger" to the food search. Run: python add_chicken_burger.py"""
import shutil
from pathlib import Path

p = Path("risk/diet.py")
s = p.read_text(encoding="utf-8")
if "EXTRA_FOODS" in s:
    raise SystemExit("Already added.")

extra = '''# Foods missing from INDB, per 100 g.
# Chicken burger: takeaway, UK CoFID figures via patient.info (free sugar not given)
EXTRA_FOODS = [
    {"food_name": "Chicken burger", "energy_kcal": 235, "carb_g": 23, "protein_g": 13,
     "fat_g": 11, "fibre_g": 1.3, "sodium": 560},
]


def _table():'''
anchor = "    cols = {}\n    for k, _label, col in NUTRIENTS:"
if s.count("def _table():") != 1 or s.count(anchor) != 1:
    raise SystemExit("diet.py looks different, nothing changed.")
add = '''    sod = next((c for c in df.columns if "sodium" in str(c).lower()), "sodium_mg")
    more = pd.DataFrame(EXTRA_FOODS).rename(columns={"sodium": sod})
    df = pd.concat([df, more], ignore_index=True)
'''
s = s.replace("def _table():", extra, 1).replace(anchor, add + anchor, 1)
shutil.copy(p, str(p) + ".bak")
p.write_text(s, encoding="utf-8")
print("Done")
