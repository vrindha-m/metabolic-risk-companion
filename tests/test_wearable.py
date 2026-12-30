import math

from risk import wearable as w


def test_hrv_profiles_are_ordered():
    low = w.hrv_features(w.simulate_rr("low", 5, 1))
    high = w.hrv_features(w.simulate_rr("high", 5, 1))
    assert low["rmssd"] > high["rmssd"]          # relaxed has higher HRV
    assert high["lf_hf"] > low["lf_hf"]          # stressed has sympathetic dominance
    assert high["mean_hr"] > low["mean_hr"]


def test_known_hf_signal_gives_low_lf_hf():
    # RR modulated only at 0.25 Hz (HF band) -> LF/HF must be well below 1
    import numpy as np
    t, rr = 0.0, []
    while t < 300:
        v = 900 + 40 * np.sin(2 * np.pi * 0.25 * t)
        rr.append(v)
        t += v / 1000
    assert w.hrv_features(rr)["lf_hf"] < 0.2


def test_short_recording_rejected():
    try:
        w.hrv_features([800] * 30)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_autonomic_index_and_fusion():
    good, _ = w.autonomic_index(rmssd=55, lf_hf=1.0, rhr=55, sleep=8, steps=10000)
    bad, _ = w.autonomic_index(rmssd=15, lf_hf=5, rhr=95, sleep=4, steps=1000)
    assert good == 0.0 and bad == 1.0
    none, parts = w.autonomic_index()
    assert none is None and parts == {}
    assert w.fuse(0.5, None) == 0.5
    assert math.isclose(w.fuse(0.5, 1.0), 0.55)
