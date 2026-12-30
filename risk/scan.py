"""Read a photo of a lab report and pull out the values the dashboard can use.

Runs fully on this computer (RapidOCR, no internet, nothing is stored). The OCR
library is imported only when a photo is scanned. OCR can misread digits, so the
dashboard always shows the values for the person to check before scoring.
"""
import io
import re

MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 2200
_engine = {}


class ScanUnavailable(Exception):
    pass


class BadScan(Exception):
    pass


# ---------------------------------------------------------------- OCR

def ocr_lines(data):
    """Image bytes -> list of text rows (words on the same line joined left to right)."""
    if len(data) > MAX_BYTES:
        raise BadScan("Photo is too big (max 10 MB).")
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        raise ScanUnavailable("Scanner is not installed. Run: pip install rapidocr-onnxruntime")
    import numpy as np
    from PIL import Image, ImageOps
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise BadScan("That file is not a readable image (use JPG or PNG).")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    if "e" not in _engine:
        _engine["e"] = RapidOCR()
    result, _ = _engine["e"](np.array(img))
    boxes = []
    for box, text, _conf in (result or []):
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        boxes.append((sum(ys) / 4, min(xs), max(ys) - min(ys), text))
    return group_rows(boxes)


def group_rows(boxes):
    """boxes: (y_center, x_left, height, text). Words whose y is close share a row."""
    if not boxes:
        return []
    boxes = sorted(boxes)
    heights = sorted(b[2] for b in boxes)
    tol = max(4.0, 0.6 * heights[len(heights) // 2])
    rows, cur, cur_y = [], [], None
    for b in boxes:
        if cur and abs(b[0] - cur_y) > tol:
            rows.append(cur)
            cur = []
        cur.append(b)
        cur_y = sum(x[0] for x in cur) / len(cur)
    rows.append(cur)
    return [" ".join(t for _, _, _, t in sorted(r, key=lambda b: b[1])) for r in rows]


# ---------------------------------------------------------------- parsing

NUM = r"(\d+(?:[.,]\d+)?)"
SKIP_GLUCOSE = re.compile(r"hb\s*a\s*[1l]c|hba|a1c|glycat|glycos|average\s*glucose|\beag\b|urine|csf")
POST = re.compile(r"post|\bpp\b|ppbs|ppbg|random|\brbs\b|2 ?h(?:r|our)|ogtt|after")
FASTING = re.compile(r"fasting|\bfbs\b|\bfbg\b|\bfbsl\b|\bfpg\b")
GLUCOSE = re.compile(r"glucose|blood\s*sugar|\bsugar\b|\bfbs\b|\bfbg\b|\bppbs\b|\bfpg\b|\brbs\b")


def _num(s):
    return float(s.replace(",", "."))


def _after(row, match_end):
    m = re.search(NUM, row[match_end:])
    return _num(m.group(1)) if m else None


def _first(row, pattern):
    m = re.search(pattern, row)
    return _after(row, m.end()) if m else None


def _put(found, key, value, row, note=""):
    if value is not None and key not in found:
        found[key] = {"value": value, "row": row.strip(), "note": note}


def parse_lines(lines):
    """Text rows -> {key: {value, row, note}}. Values are in mg/dL, mmHg, kg, cm, years."""
    found = {}
    for raw in lines:
        row = " ".join(raw.lower().split())
        if not row:
            continue
        mmol = "mmol" in row

        # age and sex
        m = re.search(r"\bage\b[^0-9]{0,12}(\d{1,3})\b", row) or \
            re.search(r"\b(\d{1,3})\s*(?:y|yr|yrs|year|years)\b", row)
        if m and 1 <= int(m.group(1)) <= 110:
            _put(found, "age", float(m.group(1)), raw)
        m = re.search(r"\b(?:sex|gender)\b[^a-z]{0,6}(male|female|m|f)\b", row) or \
            re.search(r"\b(male|female)\b", row) or \
            re.search(r"\d\s*(?:y|yr|yrs|years?)\s*[/,]?\s*(m|f)\b", row)
        if m:
            _put(found, "sex", 1.0 if m.group(1).startswith("m") else 0.0, raw)

        # blood pressure like 120/80
        if re.search(r"\bbp\b|blood\s*pressure", row):
            m = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", row)
            if m and 70 <= int(m.group(1)) <= 260 and 40 <= int(m.group(2)) <= 150:
                _put(found, "sbp", float(m.group(1)), raw)
                _put(found, "dbp", float(m.group(2)), raw)

        # glucose (fasting and post-meal kept apart)
        if GLUCOSE.search(row) and not SKIP_GLUCOSE.search(row):
            v = _first(row, GLUCOSE.pattern)
            if v is not None:
                note = ""
                if mmol or v < 30:
                    v, note = v * 18.016, "converted from mmol/L"
                if 30 <= v <= 600:
                    key = "glucose_pp" if POST.search(row) else \
                        "glucose_fasting" if FASTING.search(row) else "glucose_other"
                    _put(found, key, round(v, 1), raw, note)

        # lipids
        if re.search(r"cholesterol|\bchol\b", row):
            v = _first(row, r"cholesterol|\bchol\b")
            if v is not None:
                if re.search(r"hdl|ldl|vldl|ratio|non", row):
                    if "hdl" in row and not re.search(r"ldl/|/hdl|ratio|non|vldl", row.replace("hdl", "", 1)) \
                            and not re.search(r"non[- ]?hdl", row):
                        conv = mmol or v < 5
                        w = v * 38.67 if conv else v
                        if 10 <= w <= 120:
                            _put(found, "hdl", round(w, 1), raw, "converted from mmol/L" if conv else "")
                else:
                    conv = mmol or v < 15
                    w = v * 38.67 if conv else v
                    if 80 <= w <= 600:
                        _put(found, "chol", round(w, 1), raw, "converted from mmol/L" if conv else "")
        elif re.search(r"\bhdl\b", row) and not re.search(r"ldl|ratio|non", row):
            v = _first(row, r"\bhdl\b")
            if v is not None:
                conv = mmol or v < 5
                w = v * 38.67 if conv else v
                if 10 <= w <= 120:
                    _put(found, "hdl", round(w, 1), raw, "converted from mmol/L" if conv else "")
        if re.search(r"triglyceride|\btgl?\b", row):
            v = _first(row, r"triglycerides?|\btgl?\b")
            if v is not None:
                conv = mmol or v < 10
                w = v * 88.57 if conv else v
                if 30 <= w <= 1500:
                    _put(found, "tg", round(w, 1), raw, "converted from mmol/L" if conv else "")

        # body measures
        if re.search(r"\bbmi\b|body\s*mass\s*index", row):
            v = _first(row, r"\bbmi\b|body\s*mass\s*index")
            if v is not None and 10 <= v <= 60:
                _put(found, "bmi", round(v, 1), raw)
        if re.search(r"\bweight\b|\bwt\b", row):
            v = _first(row, r"\bweight\b|\bwt\b")
            if v is not None and 20 <= v <= 250:
                _put(found, "weight", v, raw)
        if re.search(r"\bheight\b|\bht\b", row):
            v = _first(row, r"\bheight\b|\bht\b")
            if v is not None:
                v = v * 100 if v < 3 else v
                if 100 <= v <= 220:
                    _put(found, "height", v, raw)

        # insulin (not resistance / HOMA / C-peptide)
        if re.search(r"\binsulin\b", row) and not re.search(r"resist|homa|peptide|antibod", row):
            v = _first(row, r"\binsulin\b")
            if v is not None and 0 < v <= 500:
                _put(found, "insulin", v, raw)

    if "bmi" not in found and "weight" in found and "height" in found:
        h = found["height"]["value"] / 100
        _put(found, "bmi", round(found["weight"]["value"] / (h * h), 1),
             found["weight"]["row"] + " + " + found["height"]["row"], "worked out from weight and height")
    return found


def form_values(found):
    """Found values -> {dashboard form field name: value string}. Also returns notes."""
    out, notes = {}, []

    def f(v):
        return f"{v:g}"

    v = found
    if "age" in v:
        out["h_age"] = out["d_Age"] = f(v["age"]["value"])
    if "sex" in v:
        out["h_sex"] = f(v["sex"]["value"])
    if "sbp" in v:
        out["h_trestbps"] = f(v["sbp"]["value"])
    if "dbp" in v:
        out["d_BloodPressure"] = f(v["dbp"]["value"])
    if "chol" in v:
        out["h_chol"] = f(v["chol"]["value"])
    if "hdl" in v:
        out["hdl"] = f(v["hdl"]["value"])
    if "tg" in v:
        out["tg"] = f(v["tg"]["value"])
    if "bmi" in v:
        out["d_BMI"] = f(v["bmi"]["value"])
    if "insulin" in v:
        out["d_Insulin"] = f(v["insulin"]["value"])
    if "glucose_fasting" in v:
        out["h_fbs"] = "1" if v["glucose_fasting"]["value"] > 120 else "0"
    if "glucose_pp" in v:
        out["d_Glucose"] = f(v["glucose_pp"]["value"])
    elif "glucose_fasting" in v:
        out["d_Glucose"] = f(v["glucose_fasting"]["value"])
        notes.append("The diabetes model's glucose input was measured 2 hours after a sugar drink. "
                     "Your fasting glucose was used instead, so diabetes risk may be a little low.")
    elif "glucose_other" in v:
        out["d_Glucose"] = f(v["glucose_other"]["value"])
        notes.append("The report does not say whether glucose was fasting, so only the diabetes glucose input was filled.")
    return out, notes
