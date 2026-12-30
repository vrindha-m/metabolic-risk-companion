import logging

from django.contrib.auth.decorators import login_required
from django.db import DatabaseError
from django.shortcuts import redirect, render

from . import food as food_mod
from . import diet, guidance, lifestyle, ml, scan, wearable
from .models import Assessment

log = logging.getLogger(__name__)


def _fields(cols, defaults, prefix, get):
    out = []
    for c in cols:
        name = prefix + c
        d = defaults.get(c)
        default = "" if d is None or d != d else f"{d:g}"
        out.append({"name": name, "label": ml.label(c), "hint": ml.HINTS.get(c, ""),
                    "value": get.get(name, default)})
    return out


def _save_history(request, result):
    """Remember this run for the user. Never breaks the dashboard if the DB is not ready."""
    try:
        q = request.GET.copy()
        q.pop("view", None)
        qs = q.urlencode()
        last = Assessment.objects.filter(user=request.user).first()
        if last and last.query == qs:  # page refresh: do not save twice
            return
        Assessment.objects.create(
            user=request.user, score=float(result["score"]), level=result["level"],
            p_cvd=int(result["p_cvd"]), p_dia=int(result["p_dia"]),
            burden_pct=int(result["burden_pct"]), query=qs)
    except Exception:
        log.exception("could not save history")


def _guidance(result, get):
    """Preventive tips from the person's own numbers. Never breaks the dashboard."""
    try:
        keys = {"sbp": "h_trestbps", "dbp": "d_BloodPressure", "glucose": "d_Glucose", "bmi": "d_BMI",
                "chol": "h_chol", "tg": "tg", "hdl": "hdl", "sex": "h_sex"}
        vals = {k: ml._num(get.get(name, "")) for k, name in keys.items()}
        up = {d["feature"] for d in result["cvd_drivers"] + result["dia_drivers"] if d["up"]}
        return guidance.suggest(vals, up, result["level"])
    except Exception:
        log.exception("could not build guidance")
        return None


def index(request):
    view = request.GET.get("view", "i")
    ctx = {"view": view if view in ("i", "c", "e") else "i"}
    try:
        st = ml.get_state()
    except Exception as e:  # missing csv, bad columns, missing package
        ctx["error"] = str(e)
        return render(request, "risk/index.html", ctx)

    ctx["heart_fields"] = _fields(st["heart_cols"], st["heart_defaults"], "h_", request.GET)
    ctx["dia_fields"] = _fields(st["dia_cols"], st["dia_defaults"], "d_", request.GET)
    ctx["wear_fields"] = [{"name": n, "label": lab, "value": request.GET.get(n, "")}
                          for n, lab in wearable.FIELDS]
    ctx["tg"] = request.GET.get("tg", "")
    ctx["hdl"] = request.GET.get("hdl", "")
    ctx["presets"] = st["presets"]

    if any(k.startswith("h_") for k in request.GET):
        try:
            ctx["result"] = ml.predict(request.GET)
        except Exception as e:
            ctx["error"] = f"Prediction error: {e}"
        else:
            _save_history(request, ctx["result"])
            ctx["guidance"] = _guidance(ctx["result"], request.GET)
    return render(request, "risk/index.html", ctx)


def about(request):
    return render(request, "risk/about.html", {"page": "about"})


@login_required
def history(request):
    if request.method == "POST":
        try:
            Assessment.objects.filter(user=request.user).delete()
        except DatabaseError:
            log.exception("could not clear history")
        return redirect("history")
    ctx = {"page": "history"}
    try:
        ctx["items"] = list(Assessment.objects.filter(user=request.user)[:50])
    except DatabaseError:
        ctx["db_error"] = True
    return render(request, "risk/history.html", ctx)


@login_required
def food(request):
    ctx = {"page": "food", "available": food_mod.available()}
    if request.method == "POST":
        photo = request.FILES.get("photo")
        if not photo:
            ctx["error"] = "Choose or take a photo first."
        elif photo.size > food_mod.MAX_BYTES:
            ctx["error"] = "Photo is too big (max 10 MB)."
        else:
            try:
                ctx["preds"] = food_mod.predict(photo.read())
            except (food_mod.FoodUnavailable, food_mod.BadImage) as e:
                ctx["error"] = str(e)
            except Exception as e:
                log.exception("food prediction failed")
                ctx["error"] = f"Could not process the photo: {e}"
    return render(request, "risk/food.html", ctx)


def _review_fields(cols, defaults, prefix, vals, group):
    out = []
    for c in cols:
        name = prefix + c
        d = defaults.get(c)
        default = "" if d is None or d != d else f"{d:g}"
        out.append({"name": name, "label": ml.label(c), "hint": ml.HINTS.get(c, ""), "group": group,
                    "value": vals.get(name, default), "from_report": name in vals})
    return out


@login_required
def scan_report(request):
    ctx = {"page": "scan"}
    if request.method != "POST":
        return render(request, "risk/scan.html", ctx)
    photo = request.FILES.get("photo")
    if not photo:
        ctx["error"] = "Choose or take a photo of the report first."
        return render(request, "risk/scan.html", ctx)
    if photo.size > scan.MAX_BYTES:
        ctx["error"] = "Photo is too big (max 10 MB)."
        return render(request, "risk/scan.html", ctx)
    try:
        lines = scan.ocr_lines(photo.read())
    except (scan.ScanUnavailable, scan.BadScan) as e:
        ctx["error"] = str(e)
        return render(request, "risk/scan.html", ctx)
    except Exception as e:
        log.exception("report scan failed")
        ctx["error"] = f"Could not read the photo: {e}"
        return render(request, "risk/scan.html", ctx)

    ctx["lines"] = lines
    found = scan.parse_lines(lines)
    vals, notes = scan.form_values(found)
    if not vals:
        ctx["nothing"] = True
        return render(request, "risk/scan.html", ctx)
    try:
        st = ml.get_state()
    except Exception as e:
        ctx["error"] = str(e)
        return render(request, "risk/scan.html", ctx)
    fields = (_review_fields(st["heart_cols"], st["heart_defaults"], "h_", vals, "Heart")
              + _review_fields(st["dia_cols"], st["dia_defaults"], "d_", vals, "Diabetes"))
    for name, label in (("tg", "Triglycerides (mg/dl)"), ("hdl", "HDL cholesterol (mg/dl)")):
        fields.append({"name": name, "label": label, "hint": "", "group": "Extra",
                       "value": vals.get(name, ""), "from_report": name in vals})
    ctx["report_fields"] = [f for f in fields if f["from_report"]]
    ctx["default_fields"] = [f for f in fields if not f["from_report"]]
    ctx["notes"] = notes
    ctx["sources"] = [{"key": k, "value": v["value"], "row": v["row"], "note": v["note"]}
                      for k, v in found.items()]
    return render(request, "risk/scan.html", ctx)


def _opt_float(raw, lo, hi):
    try:
        v = float(str(raw).replace(",", "."))
    except ValueError:
        return None
    return v if lo <= v <= hi else None


@login_required
def lifestyle_page(request):
    items = request.session.get("diet_items", [])
    ctx = {"page": "lifestyle", "diet_ok": diet.available(), "answers": {}}
    ctx_labels = [label for _, label, _ in diet.NUTRIENTS]
    if request.method == "POST":
        action = request.POST.get("action")
        if action == "add":
            name = request.POST.get("name", "")
            grams = _opt_float(request.POST.get("grams", ""), 1, diet.MAX_GRAMS)
            try:
                if grams is None:
                    ctx["error"] = f"Enter grams between 1 and {diet.MAX_GRAMS}."
                elif len(items) >= 30:
                    ctx["error"] = "Up to 30 foods per day."
                else:
                    diet.nutrients(name, grams)  # checks that the food exists
                    items.append({"name": name, "grams": grams})
                    request.session["diet_items"] = items
            except diet.DietUnavailable as e:
                ctx["error"] = str(e)
            except KeyError:
                ctx["error"] = "That food is not in the food table. Search and pick one from the list."
        elif action == "remove":
            try:
                items.pop(int(request.POST.get("index", "-1")))
                request.session["diet_items"] = items
            except (ValueError, IndexError):
                pass
        elif action == "clear":
            items = []
            request.session["diet_items"] = items
        elif action == "advice":
            p = request.POST
            ans = {"smoking": p.get("smoking") if p.get("smoking") in lifestyle.SMOKING else None,
                   "alcohol": p.get("alcohol") if p.get("alcohol") in lifestyle.ALCOHOL else None,
                   "activity": _opt_float(p.get("activity", ""), 0, 5000),
                   "hba1c": _opt_float(p.get("hba1c", ""), 3, 20),
                   "hypertension": p.get("hypertension") == "on",
                   "heart_disease": p.get("heart_disease") == "on"}
            ctx["answers"] = ans
            ctx["advice_asked"] = True
            ctx["raw"] = {k: p.get(k, "") for k in ("activity", "hba1c")}
            ctx["_ans"] = ans

    q = request.GET.get("q", "").strip()
    ctx["q"] = q
    if diet.available():
        try:
            if q:
                ctx["results"] = diet.search(q)
                ctx["searched"] = True
            if items:
                rows, totals, missing = diet.summarise(items)
                keys = [k for k, _, _ in diet.NUTRIENTS]
                for r in rows:
                    r["cells"] = [(label, r["n"][k]) for k, label in zip(keys, ctx_labels)]
                    # per 100 g, using UK front-of-pack traffic light limits
                    fat, sugar, sodium = ((r["n"].get(k) or 0) * 100 / r["grams"] for k in ("fat", "sugar", "sodium"))
                    if fat > 17.5 or sugar > 22.5 or sodium > 600:
                        r["verdict"] = "Unhealthy: limit"
                    elif fat <= 6 and sugar <= 5 and sodium <= 300:
                        r["verdict"] = "Healthy"
                    else:
                        r["verdict"] = "Moderate"
                ctx.update(rows=rows, totals=totals, missing=missing,
                           totals_list=[(label, totals[k]) for k, label, _ in diet.NUTRIENTS])
                ctx["_totals"] = totals
        except diet.DietUnavailable as e:
            ctx["error"] = str(e)
        except Exception:
            log.exception("diet table problem")
            ctx["error"] = "The food table could not be read."
    if ctx.get("advice_asked"):
        ctx["advice"] = lifestyle.advice(ctx.pop("_ans"), ctx.get("_totals"))
    else:
        ctx.pop("_ans", None)
    ctx.pop("_totals", None)
    ctx["nutrient_labels"] = [label for _, label, _ in diet.NUTRIENTS]
    return render(request, "risk/lifestyle.html", ctx)
