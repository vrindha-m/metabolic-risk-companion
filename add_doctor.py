"""Put a doctor photo in the dashboard banner, in place of the heart drawing.
Save the photo in Downloads as doctor.jpg (or .png / .webp), then run: python add_doctor.py
"""
import base64
import io
import re
from pathlib import Path

from PIL import Image, ImageOps

page = Path("risk/templates/risk/index.html")
photos = [p for p in (Path.home() / "Downloads").glob("doctor*")
          if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".avif")]
if not photos:
    raise SystemExit("No photo found. Save it in Downloads with the name doctor.jpg")
photo = max(photos, key=lambda p: p.stat().st_mtime)

img = ImageOps.exif_transpose(Image.open(photo)).convert("RGBA")
img.thumbnail((900, 900))
white = Image.new("RGB", img.size, "white")
white.paste(img, mask=img)
buf = io.BytesIO()
white.save(buf, "JPEG", quality=85)
tag = ('<img class="doc" alt="Doctor" style="flex:1 1 300px;min-width:0;max-width:520px;width:100%;'
       'height:380px;object-fit:cover;object-position:top;border-radius:14px" '
       'src="data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode() + '">')

html = page.read_text(encoding="utf-8")
m = re.search(r"<!--hero-->.*?<!--/hero-->", html, re.S)
if not m:
    raise SystemExit("Banner not found. Run apply_theme.py first.")
hero, n = re.subn(r'<svg\b.*?</svg>|<img class="doc"[^>]*>', lambda _: tag, m.group(0), count=1, flags=re.S)
if not n:
    raise SystemExit("Could not find the picture inside the banner.")
page.write_text(html[:m.start()] + hero + html[m.end():], encoding="utf-8")
print("Added photo:", photo.name)
