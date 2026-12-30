"""Make the Diet model page use values from the last scanned report. Run: python report_to_diet.py"""
import shutil
from pathlib import Path

views, nh, tpl = Path("risk/views.py"), Path("risk/nhanes.py"), Path("risk/templates/risk/diet_model.html")
texts = {p: p.read_text(encoding="utf-8") for p in (views, nh, tpl)}
if "report_values" in texts[nh]:
    raise SystemExit("Already applied.")


def swap(path, old, new):
    if texts[path].count(old) != 1:
        raise SystemExit(f"{path} looks different, nothing changed: {old}")
    texts[path] = texts[path].replace(old, new)


swap(views, "    found = scan.parse_lines(lines)\n", '''    found = scan.parse_lines(lines)
    report = {k: v["value"] for k, v in found.items()}
    for line in lines:
        m = re.search(r"(?:hb\\s*a\\s*[1l]c|glycated h[a-z]*)[^0-9]{0,25}(\\d{1,2}(?:[.]\\d+)?)\\s*%", line.lower())
        if m and 3 <= float(m.group(1)) <= 20:
            report["hba1c"] = float(m.group(1))
            break
    request.session["report_values"] = report  # used by the Diet model page
''')
swap(views, "def scan_report(request):", "def scan_report(request):\n    import re")
swap(nh, '        ctx["fields"] = [{"name": c, "label": label, "value": values[c]} for c, label in FIELDS]\n',
     '''        report = getattr(request, "session", {}).get("report_values", {})
        names = {"male": "sex"}
        used = set()
        if not request.GET:
            for c, _ in FIELDS:
                if names.get(c, c) in report:
                    values[c] = f"{report[names.get(c, c)]:g}"
                    used.add(c)
        ctx["from_report"] = len(used)
        ctx["fields"] = [{"name": c, "label": label, "value": values[c], "report": c in used}
                         for c, label in FIELDS]
''')
swap(tpl, "<td>{{ f.label }}</td>", "<td>{{ f.label }}{% if f.report %} <b>(from your report)</b>{% endif %}</td>")
swap(tpl, '  <form method="get">\n', '''  {% if from_report %}
  <p class="note">{{ from_report }} values are from your last scanned report. Check them. The other boxes hold typical
    (median) values from the training data, so change them to your own.</p>
  {% else %}
  <p class="note">These are typical (median) values from the training data, not yours. Enter your own, or scan a report
    on the Scan report page first.</p>
  {% endif %}
  <form method="get">
''')
for p, s in texts.items():
    shutil.copy(p, str(p) + ".reportbak")
    p.write_text(s, encoding="utf-8")
print("Done")
