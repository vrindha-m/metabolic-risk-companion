"""Download NHANES 2017 to March 2020 files into data/raw/nhanes."""
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
FILES = "DEMO BMX BPXO GHB GLU TCHOL HDL DIQ MCQ SMQ ALQ PAQ DR1TOT".split()
out = Path("data/raw/nhanes")
out.mkdir(parents=True, exist_ok=True)

for f in FILES:
    name = f"P_{f}.xpt"
    try:
        req = Request(BASE + name, headers={"User-Agent": "Mozilla/5.0"})
        data = urlopen(req, timeout=120).read()
        if not data.startswith(b"HEADER RECORD"):
            raise ValueError("not a data file")
        (out / name).write_bytes(data)
        print(f"OK     {name}  {len(data) / 1e6:.1f} MB")
    except Exception as e:
        print(f"FAILED {name}: {e}")
