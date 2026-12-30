"""Lifestyle page: pick a portion instead of typing grams, and rate each food. Run: python food_portion.py"""
import re
import shutil
from pathlib import Path

page = Path("risk/templates/risk/lifestyle.html")
views = Path("risk/views.py")

SELECT = """<select name="grams" style="width:210px">
            <option value="15">1 spoon (about 15 g)</option>
            <option value="50">1 piece or slice (about 50 g)</option>
            <option value="100" selected>1 small serving (about 100 g)</option>
            <option value="150">1 cup or bowl (about 150 g)</option>
            <option value="250">1 plate (about 250 g)</option>
            <option value="400">1 large plate (about 400 g)</option>
          </select>"""

VERDICT = """r["cells"] = [(label, r["n"][k]) for k, label in zip(keys, ctx_labels)]
                    # per 100 g, using UK front-of-pack traffic light limits
                    fat, sugar, sodium = ((r["n"].get(k) or 0) * 100 / r["grams"] for k in ("fat", "sugar", "sodium"))
                    if fat > 17.5 or sugar > 22.5 or sodium > 600:
                        r["verdict"] = "Unhealthy: limit"
                    elif fat <= 6 and sugar <= 5 and sodium <= 300:
                        r["verdict"] = "Healthy"
                    else:
                        r["verdict"] = "Moderate\""""

h, v = page.read_text(encoding="utf-8"), views.read_text(encoding="utf-8")
if 'r.verdict' in h:
    raise SystemExit("Already applied.")
h, a = re.subn(r'<input name="grams"[^>]*>', lambda _: SELECT, h)
old = 'r["cells"] = [(label, r["n"][k]) for k, label in zip(keys, ctx_labels)]'
checks = [a == 1, old in v, "<th>Food</th>" in h, "<td>{{ r.name }}</td>" in h, "<tr><td><b>Total</b></td>" in h]
if not all(checks):
    raise SystemExit(f"Page looks different, nothing changed. {checks}")
h = h.replace("<th>Food</th>", "<th>Food</th><th>Healthy?</th>")
h = h.replace("<td>{{ r.name }}</td>", "<td>{{ r.name }}</td><td><b>{{ r.verdict }}</b></td>")
h = h.replace("<tr><td><b>Total</b></td>", "<tr><td><b>Total</b></td><td></td>")
h = h.replace("Search a food, enter how many grams you ate, and press Add.", "Search a food, choose a portion, and press Add.")
h = h.replace("{% if missing %}", '<p class="note">Portion weights are approximate. The rating is a rough rule based on fat, sugar and salt per 100 g, not medical advice.</p>\n  {% if missing %}', 1)
shutil.copy(page, str(page) + ".portionbak")
shutil.copy(views, str(views) + ".portionbak")
page.write_text(h, encoding="utf-8")
views.write_text(v.replace(old, VERDICT), encoding="utf-8")
print("Done")
