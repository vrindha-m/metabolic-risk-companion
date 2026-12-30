"""Food photo classifier (MobileNetV3-small, 25 Indian dishes).

Optional extension: it does NOT feed the risk score. Torch is imported only when a
photo is classified, so the rest of the dashboard works without it. Needs
data/food/food_cnn.pt and data/food/class_names.json (made by train_food.py).
Nutrition is shown only if data/food/class_to_indb.csv exists locally.
"""
import csv
import io
import json
import logging
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FOOD_DIR = BASE / "data" / "food"
MODEL_PATH = FOOD_DIR / "food_cnn.pt"
CLASSES_PATH = FOOD_DIR / "class_names.json"
NUTRI_PATH = FOOD_DIR / "class_to_indb.csv"
IMG = 224
MAX_BYTES = 10 * 1024 * 1024
MIN_PCT = 60  # below this the guess is shown as "not sure"
MAX_FAT_G = 40  # per 100 g; higher INDB values here count frying oil, so hide them
NUTRI_COLS = [("energy_kcal", "Energy (kcal)"), ("carb_g", "Carbs (g)"),
              ("protein_g", "Protein (g)"), ("fat_g", "Fat (g)"),
              ("freesugar_g", "Free sugar (g)"), ("fibre_g", "Fibre (g)")]

# General guidance per dish (rule of thumb, not medical advice)
ADVICE = {
    'Biryani': ('Eat in moderation', 'Take a small portion with salad or raita.'),
    'Butter chicken': ('Limit this', 'Rich in butter and cream. Grilled or home-style chicken curry is better.'),
    'Chappati': ('Good choice', 'Choose whole wheat without ghee, with vegetables or dal.'),
    'Chicken tandoori': ('Good choice', 'Good protein. Remove the skin and add salad.'),
    'Chole bhature': ('Limit this', 'Bhature is deep fried. Chole with chappati is better.'),
    'Dal makhani': ('Eat in moderation', 'Has butter and cream. Plain dal is better.'),
    'Dhokla': ('Good choice', 'Steamed. Watch the added sugar and salt.'),
    'Dosa': ('Eat in moderation', 'Use little oil and take plenty of sambar.'),
    'Gajar halwa': ('Limit this', 'High in sugar and ghee.'),
    'Ghevar': ('Limit this', 'Fried sweet, high in sugar.'),
    'Gulab jamun': ('Limit this', 'Fried sweet in sugar syrup.'),
    'Idli': ('Good choice', 'Steamed. Take with sambar.'),
    'Jalebi': ('Limit this', 'Fried and soaked in sugar syrup.'),
    'Kadai_paneer': ('Eat in moderation', 'Has oil and full-fat paneer. Take a small portion.'),
    'Kathi roll': ('Eat in moderation', 'Prefer whole wheat, more vegetables and less oil.'),
    'Kofta': ('Limit this', 'Usually deep fried in a rich gravy.'),
    'Masala bhindi': ('Good choice', 'A vegetable dish. Cook with little oil.'),
    'Meduvada': ('Limit this', 'Deep fried. Idli is a better choice.'),
    'Pani puri': ('Limit this', 'Fried puris and salty water.'),
    'Pav bhaji': ('Eat in moderation', 'Use less butter and more vegetables.'),
    'Poori': ('Limit this', 'Deep fried. Chappati is better.'),
    'Rasgulla': ('Limit this', 'High in sugar.'),
    'Samosa': ('Limit this', 'Deep fried snack.'),
    'Toor dal': ('Good choice', 'Good protein and fibre. Use little oil and salt.'),
    'Vada pav': ('Limit this', 'Fried filling in refined flour bread.'),
}

_cache = {}


class FoodUnavailable(Exception):
    pass


class BadImage(Exception):
    pass


def available():
    return MODEL_PATH.exists() and CLASSES_PATH.exists()


def clean_name(cls):
    return cls.replace("_", " ").strip().capitalize()


def nutrition_table(path=NUTRI_PATH):
    """class -> list of (label, value), or None when INDB had no match."""
    path = Path(path)
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                matched = float(row.get("n_matches") or 0) > 0
            except ValueError:
                matched = False
            if not matched or float(row.get("fat_g") or 0) > MAX_FAT_G:
                out[row["class"]] = None
                continue
            out[row["class"]] = [(lab, row[c]) for c, lab in NUTRI_COLS if row.get(c) not in (None, "")]
    return out


def _load():
    if "model" in _cache:
        return _cache["model"], _cache["classes"]
    if not available():
        raise FoodUnavailable("Food model is not in this copy of the project "
                              "(data/food/food_cnn.pt). Run train_food.py to create it.")
    try:
        import torch
        import torch.nn as nn
        from torchvision import models
    except ImportError as e:
        raise FoodUnavailable(f"torch/torchvision not installed: {e}")
    classes = json.loads(CLASSES_PATH.read_text())
    m = models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(classes))
    m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    m.eval()
    _cache["model"], _cache["classes"] = m, classes
    return m, classes


CLIP_MIN_PCT = 40  # CLIP spreads its score over many names
ALIASES = {"chicken biryani": "Biryani", "vegetable biryani": "Biryani", "medu vada": "Meduvada",
           "dal curry": "Toor dal", "kadai paneer": "Kadai_paneer"}


def clip_predict(img, classes, top=3):
    """Results from CLIP, or None so the trained 25-dish model is used instead."""
    try:
        from . import food_clip
        found = food_clip.classify(img, top)
    except Exception:
        logging.getLogger(__name__).exception("CLIP not usable, using the 25-dish model")
        return None
    if found[0][0] in food_clip.NOT_FOOD:
        raise BadImage("This does not look like a food photo.")
    table = nutrition_table()
    out = []
    for name, p in found:
        if name in food_clip.NOT_FOOD:
            continue
        cls = ALIASES.get(name) or next((c for c in classes if clean_name(c).lower() == name.lower()), None)
        out.append({"name": name[0].upper() + name[1:], "pct": round(p * 100),
                    "sure": p * 100 >= CLIP_MIN_PCT, "nutrition": table.get(cls), "has_table": bool(table),
                    "health": food_clip.TIPS[food_clip.RATING[name]]})
    return out


def predict(data, top=3):
    """Classify image bytes. Returns [{'name', 'pct', 'nutrition'}], best first."""
    if len(data) > MAX_BYTES:
        raise BadImage("Photo is too big (max 10 MB).")
    model, classes = _load()
    import torch
    from PIL import Image, ImageOps
    from torchvision import transforms
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        img = ImageOps.exif_transpose(img).convert("RGB")  # phone photos may be rotated
    except Exception:
        raise BadImage("That file is not a readable image (use JPG or PNG).")
    found = clip_predict(img, classes, top)
    if found:
        return found
    tf = transforms.Compose([
        transforms.Resize((IMG, IMG)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    with torch.no_grad():
        probs = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0]
    vals, idx = probs.topk(min(top, len(classes)))
    table = nutrition_table()
    out = []
    for v, i in zip(vals.tolist(), idx.tolist()):
        cls = classes[i]
        out.append({"name": clean_name(cls), "pct": round(v * 100),
                    "nutrition": table.get(cls), "has_table": bool(table),
                    "sure": v * 100 >= MIN_PCT, "health": ADVICE.get(cls)})
    return out
