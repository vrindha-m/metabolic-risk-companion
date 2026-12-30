"""Wearable (HRV) module for Phase II.

Pipeline: RR intervals (ms) -> FFT power spectrum -> LF/HF, RMSSD, SDNN, heart rate
-> autonomic stress index (0..1) -> fused into the comorbidity score.

Design note: there is no public dataset that links wearable data and these clinical
datasets for the same patients, so the index is a rule-based DESIGN PARAMETER
(thresholds are approximate, cite literature in the report), not a learned model.
Demo RR series are simulated; the FFT pipeline itself is real.
"""
import numpy as np

LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.40)
FUSION_WEIGHT = 0.10   # final = (1 - w) * clinical_score + w * autonomic_index

FIELDS = [  # form name, label
    ("w_rmssd", "RMSSD (ms)"),
    ("w_lfhf", "LF/HF ratio"),
    ("w_rhr", "Resting heart rate (bpm)"),
    ("w_sleep", "Sleep (hours/night)"),
    ("w_steps", "Steps per day"),
]


def _integrate(x, y):
    return float(np.sum((y[1:] + y[:-1]) / 2.0 * np.diff(x)))


def _band_power(freqs, psd, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    if m.sum() < 2:
        return 0.0
    return _integrate(freqs[m], psd[m])


def hrv_features(rr_ms, fs=4.0):
    """HRV features from RR intervals in milliseconds (at least ~2 minutes of data)."""
    rr = np.asarray(rr_ms, dtype=float)
    rr = rr[np.isfinite(rr)]
    if len(rr) < 60 or rr.sum() < 120_000:
        raise ValueError("Need at least ~2 minutes of RR intervals (60+ beats).")
    mean_rr = float(rr.mean())
    sdnn = float(rr.std(ddof=1))
    rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2)))

    t = np.cumsum(rr) / 1000.0
    t = t - t[0]
    grid = np.arange(0.0, t[-1], 1.0 / fs)
    x = np.interp(grid, t, rr / 1000.0)
    x = x - x.mean()
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    psd = spec / (fs * np.sum(win ** 2))
    psd[1:-1] *= 2.0
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)

    lf = _band_power(freqs, psd, *LF_BAND)
    hf = _band_power(freqs, psd, *HF_BAND)
    lf_hf = lf / hf if hf > 0 else float("nan")
    return {"mean_hr": round(60000.0 / mean_rr, 1), "sdnn": round(sdnn, 1), "rmssd": round(rmssd, 1),
            "lf_power": lf, "hf_power": hf, "lf_hf": round(lf_hf, 2)}


# profile: (mean RR ms, LF amplitude ms, HF amplitude ms, noise ms)
_PROFILES = {
    "low": (1000.0, 28.0, 38.0, 4.0),        # relaxed, strong parasympathetic (HF) activity
    "moderate": (880.0, 30.0, 20.0, 6.0),
    "high": (740.0, 30.0, 12.0, 6.0),         # sympathetic dominance, low HRV
}


def simulate_rr(profile="low", minutes=5.0, seed=0):
    """Simulated RR intervals (ms) with LF (0.10 Hz) and HF (0.25 Hz) modulation."""
    mean, lf_a, hf_a, noise = _PROFILES[profile]
    rng = np.random.default_rng(seed)
    p1, p2 = rng.uniform(0, 2 * np.pi, 2)
    t, out = 0.0, []
    while t < minutes * 60:
        rr = (mean + lf_a * np.sin(2 * np.pi * 0.10 * t + p1)
              + hf_a * np.sin(2 * np.pi * 0.25 * t + p2) + rng.normal(0, noise))
        out.append(rr)
        t += rr / 1000.0
    return np.array(out)


def _clip01(v):
    return float(min(1.0, max(0.0, v)))


def autonomic_index(rmssd=float("nan"), lf_hf=float("nan"), rhr=float("nan"),
                    sleep=float("nan"), steps=float("nan")):
    """Rule-based autonomic / lifestyle stress index in 0..1 (higher = worse).
    Only inputs that are present are used. Returns (index or None, parts dict)."""
    parts = {}
    if rmssd == rmssd:
        parts["Low HRV (RMSSD)"] = _clip01((50.0 - rmssd) / 30.0)       # 50 ms -> 0, 20 ms -> 1
    if lf_hf == lf_hf:
        parts["High LF/HF"] = _clip01((lf_hf - 1.5) / 2.5)              # 1.5 -> 0, 4 -> 1
    if rhr == rhr:
        parts["High resting HR"] = _clip01((rhr - 60.0) / 30.0)         # 60 -> 0, 90 -> 1
    if sleep == sleep:
        parts["Short sleep"] = _clip01((7.0 - sleep) / 2.0)             # 7 h -> 0, 5 h -> 1
    if steps == steps:
        parts["Low activity"] = _clip01((8000.0 - steps) / 6000.0)      # 8000 -> 0, 2000 -> 1
    if not parts:
        return None, {}
    return float(np.mean(list(parts.values()))), parts


def fuse(clinical_score, index, weight=FUSION_WEIGHT):
    if index is None:
        return clinical_score
    return (1.0 - weight) * clinical_score + weight * index


def preset_inputs(name):
    """Form values for a demo patient: simulate RR -> run the real FFT pipeline."""
    f = hrv_features(simulate_rr(name, minutes=5, seed=7))
    sleep, steps = {"low": ("7.5", "9500"), "moderate": ("6.2", "5000"), "high": ("4.8", "2500")}[name]
    return {"w_rmssd": f"{f['rmssd']:g}", "w_lfhf": f"{f['lf_hf']:g}", "w_rhr": f"{round(f['mean_hr']):g}",
            "w_sleep": sleep, "w_steps": steps}
