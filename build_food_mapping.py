"""Map the 25 food image classes to INDB nutrient rows.

Run from the project folder:
    python build_food_mapping.py

Output: data/food/class_to_indb.csv  (mean of all matching INDB rows per class)
Check the printed matches: if a class looks wrong, edit KEYWORDS below and rerun.
"""
import glob
import pandas as pd

KEYWORDS = {
    "Biryani": ["biryani", "biriyani"],
    "Butter chicken": ["butter chicken", "murgh makhani"],
    "Chappati": ["chapati", "chapatti", "phulka"],
    "Chicken tandoori": ["tandoori chicken", "chicken tandoori"],
    "Chole bhature": ["chole", "bhatura", "bhature"],
    "Dal makhani": ["dal makhani", "dal makhni"],
    "Dhokla": ["dhokla"],
    "Dosa": ["dosa"],
    "Gajar halwa": ["carrot halwa"],
    "Ghevar": ["ghevar"],
    "Gulab jamun": ["gulab jamun"],
    "Idli": ["idli"],
    "Jalebi": ["jalebi"],
    "Kadai_paneer": ["kadai paneer", "kadhai paneer"],
    "Kathi roll": ["kaathi roll", "kathi roll", "kati roll"],
    "Kofta": ["kofta"],
    "Masala bhindi": ["bhindi"],
    "Meduvada": ["medu vada", "meduvada"],
    "Pani puri": ["pani puri", "golgappa", "puchka"],
    "Pav bhaji": ["pav bhaji"],
    "Poori": ["poori"],
    "Rasgulla": ["rasgulla", "rasogolla"],
    "Samosa": ["samosa"],
    "Toor dal": [],
    "Vada pav": ["vada pav", "vada pao"],
}
COLS = ["energy_kcal", "carb_g", "protein_g", "fat_g", "freesugar_g", "fibre_g"]

f = glob.glob("data/food/indb/**/INDB.xlsx", recursive=True)[0]
d = pd.read_excel(f)
names = d["food_name"].astype(str).str.lower()

rows = []
for cls, kws in KEYWORDS.items():
    mask = names.apply(lambda n: any(k in n for k in kws))
    sub = d[mask]
    print(f"\n{cls}: {len(sub)} match")
    for n in sub["food_name"].head(5):
        print("   -", n)
    row = {"class": cls, "n_matches": len(sub)}
    for c in COLS:
        row[c] = round(sub[c].mean(), 2) if len(sub) else None
    rows.append(row)

out = pd.DataFrame(rows)
out.to_csv("data/food/class_to_indb.csv", index=False)
print("\nSaved data/food/class_to_indb.csv")
print("Classes with 0 matches:", list(out[out.n_matches == 0]["class"]))
