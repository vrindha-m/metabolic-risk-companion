"""Second design pass for the dashboard. Run after apply_theme.py:  python polish.py   (undo: python polish.py undo)"""
import re
import sys
from pathlib import Path

page = Path("risk/templates/risk/index.html")

CSS = """<style id="polish">
body::before{background:#08423d!important}
.hero{position:relative;gap:48px!important;padding-top:56px!important;padding-bottom:0!important;align-items:flex-end!important;
  background-color:#0b5e57!important;background-image:linear-gradient(rgba(255,255,255,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.07) 1px,transparent 1px)!important;background-size:28px 28px!important}
.hero>div{align-self:center;padding-bottom:56px}
.hero h2{color:#fff!important;font-weight:800;letter-spacing:-.02em}
.hero p{color:#bfe9e2!important;font-weight:400!important}
.hero a{background:#ffd166!important;color:#08423d!important;border-radius:40px!important;padding:15px 34px!important}
.hero img.doc{height:440px!important;border-radius:220px 220px 0 0!important;max-width:420px!important;border:8px solid rgba(255,255,255,.18);border-bottom:0}
button.primary{background:#0f766e!important;border-color:#0f766e!important}
.how{max-width:1140px;margin:0 auto;padding:40px 18px 8px;color:#13245c}
.how h3{font-size:26px;margin:0 0 18px}
.how ol{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:28px;list-style:none;margin:0 0 30px;padding:0;counter-reset:s}
.how li{counter-increment:s;border-top:3px solid #0f766e;padding-top:14px;line-height:1.55}
.how li b{display:block;font-size:18px;margin-bottom:4px}
.how li b::before{content:counter(s) ". ";color:#0f766e}
.how nav{display:flex;flex-wrap:wrap;gap:10px}
.how nav a{text-decoration:none;color:#08423d;background:#dcf1ed;border-radius:40px;padding:10px 20px;font-weight:600}
.how nav a:hover{background:#0f766e;color:#fff}
@media(max-width:700px){.hero img.doc{height:320px!important}}
</style>
"""

SECTION = """<!--how--><section class="how">
  <h3>How it works</h3>
  <ol>
    <li><b>Enter your values</b>Type them in, or scan a lab report.</li>
    <li><b>See your risk</b>Heart disease and diabetes risk, with a combined score.</li>
    <li><b>Understand why</b>See which values pushed the risk up or down.</li>
  </ol>
  <nav aria-label="Tools">
    <a href="{% url 'scan' %}">Scan a lab report</a>
    <a href="{% url 'food' %}">Check a food photo</a>
    <a href="{% url 'lifestyle' %}">Lifestyle and diet tips</a>
    <a href="{% url 'history' %}">View history</a>
  </nav>
</section><!--/how-->"""

s = page.read_text(encoding="utf-8")
if "<!--/hero-->" not in s:
    raise SystemExit("Banner not found. Run apply_theme.py first.")
s = re.sub(r'<style id="polish">.*?</style>\n|<!--how-->.*?<!--/how-->', "", s, flags=re.S)
if sys.argv[1:] != ["undo"]:
    s = s.replace("</head>", CSS + "</head>", 1).replace("<!--/hero-->", "<!--/hero-->" + SECTION, 1)
page.write_text(s, encoding="utf-8")
print("Done")
