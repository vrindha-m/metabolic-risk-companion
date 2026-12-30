"""Move the History menu link so it comes right after About. Run: python move_history.py"""
import re
from pathlib import Path


def link(name):
    a = r"<a\b(?:(?!</a>).)*?\{% url ['\"]" + name + r"['\"] %\}(?:(?!</a>).)*?</a>"
    return re.compile(r"[ \t]*(?:<li\b[^>]*>\s*)?" + a + r"(?:\s*</li>)?\n?", re.S)


changed = 0
for f in Path(".").rglob("*.html"):
    if "venv" in f.parts:
        continue
    s = f.read_text(encoding="utf-8")
    h, a = link("history").search(s), link("about").search(s)
    if not h or not a or h.start() > a.start():
        continue
    item = h.group(0)
    between = s[h.end():a.end()]
    if not between.endswith("\n") and item.endswith("\n"):
        between += "\n"
    f.with_name(f.name + ".navbak").write_text(s, encoding="utf-8")
    f.write_text(s[:h.start()] + between + item + s[a.end():], encoding="utf-8")
    print("Updated", f)
    changed += 1
if not changed:
    print("No menu changed. Either History is already after About, or the menu is built differently.")
