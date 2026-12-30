"""Hospital-style theme for the Django site. Run in the project folder:
    python apply_theme.py          apply
    python apply_theme.py undo     restore the old look
"""
import shutil
import sys
from pathlib import Path

T = Path("risk/templates")
FILES = [T / "risk/index.html", T / "risk/base_page.html", T / "registration/base_auth.html"]

CSS = """<style id="hospital-theme">
:root{--paper:#f5f8fc;--sheet:#fff;--navy:#13245c;--navy-soft:#4a5878;--rule:#e1e8f2;--sky:#1673d6;
  --display:"Segoe UI",system-ui,-apple-system,Roboto,sans-serif}
html,body{background:var(--paper)!important;background-image:none!important}
body::before{content:"Educational screening demo. Not a medical diagnosis.";display:block;background:var(--sky);color:#fff;text-align:center;padding:9px 12px;font-size:13px}
.top{max-width:none!important;background:#fff;box-shadow:0 2px 14px rgba(19,36,92,.08);padding:16px max(18px,calc((100% - 1140px)/2)) 12px!important}
.top h1{font-size:28px!important;color:var(--navy)}
.trace{display:none!important}
.nav a{border:0!important;background:transparent!important;color:var(--navy)!important;border-bottom:3px solid transparent!important;border-radius:0!important;padding:6px 10px!important}
.nav a:hover,.nav a.on{border-bottom-color:var(--sky)!important;color:var(--sky)!important}
.wrap{margin-top:22px}
.panel{border:1px solid var(--rule)!important;border-radius:10px!important}
button,.btn{border-radius:6px!important}
button.primary{background:var(--sky)!important;border-color:var(--sky)!important;color:#fff!important}
button.primary:hover{background:var(--navy)!important;border-color:var(--navy)!important}
a:focus-visible,button:focus-visible{outline:3px solid var(--sky);outline-offset:2px}
.hero{display:flex;flex-wrap:wrap;align-items:center;gap:24px;padding:52px max(18px,calc((100% - 1140px)/2));background:linear-gradient(105deg,#fff 40%,#dcebfb)}
.hero>div{flex:1 1 320px}
.hero h2{margin:0;font-size:clamp(34px,5vw,54px);line-height:1.15;color:var(--navy)}
.hero p{color:var(--sky);font-size:19px;font-weight:600;max-width:34ch;margin:14px 0 22px}
.hero a{display:inline-block;background:var(--sky);color:#fff;text-decoration:none;font-weight:600;padding:13px 26px;border-radius:6px}
.hero svg{flex:1 1 280px;max-width:420px;width:100%}
</style>
"""

HERO = """<!--hero--><section class="hero">
  <div>
    <h2>Know your risk.<br>Understand why.</h2>
    <p>Heart disease and diabetes screening with clear explanations.</p>
    <a href="#f">Check your risk</a>
  </div>
  <svg viewBox="0 0 400 260" role="img" aria-label="Heart with a pulse line">
    <path d="M200 232C90 165 55 120 55 82c0-33 25-57 57-57 38 0 70 25 88 57 18-32 50-57 88-57 32 0 57 24 57 57 0 38-35 83-145 150z" fill="#1673d6"/>
    <path d="M20 130h110l20-35 30 80 30-100 24 72 16-17h130" fill="none" stroke="#13245c" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
</section><!--/hero-->
"""

undo = sys.argv[1:] == ["undo"]
for f in FILES:
    if not f.exists():
        print("Not found (skipped):", f)
        continue
    bak = f.with_name(f.name + ".bak")
    if undo:
        if bak.exists():
            shutil.copy(bak, f)
            print("Restored", f)
        continue
    s = f.read_text(encoding="utf-8")
    if 'id="hospital-theme"' in s:
        print("Already applied:", f)
        continue
    shutil.copy(f, bak)
    s = s.replace("</head>", CSS + "</head>", 1)
    if f.name == "index.html":
        s = s.replace('<div class="wrap">', HERO + '<div class="wrap">', 1)
    f.write_text(s, encoding="utf-8")
    print("Updated", f)
