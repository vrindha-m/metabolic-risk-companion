import numpy as np
from src.features.hrv import hrv_features


def synth_rr(freq_hz, minutes=5, base=800, amp=40):
    t, rr = 0.0, []
    while t < minutes * 60:
        v = base + amp * np.sin(2 * np.pi * freq_hz * t)
        rr.append(v)
        t += v / 1000.0
    return rr


def test_lf_dominant():
    f = hrv_features(synth_rr(0.10))
    assert f["lf_hf"] > 1


def test_hf_dominant():
    f = hrv_features(synth_rr(0.25))
    assert f["lf_hf"] < 1
