"""HRV feature extraction (time-domain + FFT/Welch frequency-domain).

Why: LF/HF ratio is a marker of autonomic nervous system balance, which is
linked to cardiometabolic risk. Input is a series of RR intervals (ms).
"""
import numpy as np
from scipy.signal import welch, detrend

_trapz = getattr(np, "trapezoid", None) or np.trapz

LF_BAND = (0.04, 0.15)   # Hz
HF_BAND = (0.15, 0.40)   # Hz


def time_domain(rr_ms):
    """SDNN, RMSSD, pNN50 from RR intervals in milliseconds."""
    rr = np.asarray(rr_ms, dtype=float)
    diff = np.diff(rr)
    return {
        "mean_hr": 60000.0 / rr.mean(),
        "sdnn": rr.std(ddof=1),
        "rmssd": np.sqrt(np.mean(diff ** 2)),
        "pnn50": 100.0 * np.mean(np.abs(diff) > 50),
    }


def frequency_domain(rr_ms, fs=4.0):
    """LF power, HF power and LF/HF ratio.

    Steps: RR is unevenly sampled -> build time axis -> interpolate to even
    fs (Hz) -> detrend -> Welch PSD (FFT based) -> integrate LF/HF bands.
    """
    rr = np.asarray(rr_ms, dtype=float)
    t = np.cumsum(rr) / 1000.0
    t -= t[0]
    t_even = np.arange(0, t[-1], 1.0 / fs)
    rr_even = np.interp(t_even, t, rr)
    rr_even = detrend(rr_even)

    nperseg = min(len(rr_even), 256)
    freqs, psd = welch(rr_even, fs=fs, nperseg=nperseg)

    def band_power(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return _trapz(psd[m], freqs[m])

    lf, hf = band_power(*LF_BAND), band_power(*HF_BAND)
    return {"lf": lf, "hf": hf, "lf_hf": lf / hf if hf > 0 else np.nan}


def hrv_features(rr_ms, fs=4.0):
    return {**time_domain(rr_ms), **frequency_domain(rr_ms, fs)}


def rolling_trend(series, window=7):
    """Rolling mean and slope for daily wearable metrics (e.g. resting HR)."""
    import pandas as pd
    s = pd.Series(series, dtype=float)
    mean = s.rolling(window).mean()
    slope = s.rolling(window).apply(
        lambda x: np.polyfit(np.arange(len(x)), x, 1)[0], raw=True)
    return pd.DataFrame({"roll_mean": mean, "roll_slope": slope})
