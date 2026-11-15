import numpy as np
import pytest

from src.features import extract_eeg_psd_features, extract_fnirs_stat_features
from src.preprocess_eeg import map_event_label
from src.preprocess_fnirs import bandpass_filter_fnirs, modified_beer_lambert_law


def test_event_labels_are_strict():
    assert map_event_label("left_hand", "mi") == 0
    assert map_event_label("right_hand", "mi") == 1
    assert map_event_label("mental_arithmetic", "ma") == 0
    assert map_event_label("baseline", "ma") == 1
    assert map_event_label("T1", "mi") is None


def test_mbll_valid_shape():
    rng = np.random.default_rng(7)
    intensity = rng.uniform(0.1, 10.0, size=(400, 72)).astype(np.float32)
    output = modified_beer_lambert_law(intensity)
    assert output.shape == (400, 72)
    assert np.isfinite(output).all()


def test_mbll_rejects_nonpositive_intensity():
    intensity = np.ones((100, 72), dtype=np.float32)
    intensity[0, 0] = 0
    with pytest.raises(ValueError, match="strictly positive"):
        modified_beer_lambert_law(intensity)


def test_fnirs_filter_rejects_invalid_cutoffs():
    signal = np.random.default_rng(1).normal(size=(300, 72))
    with pytest.raises(ValueError, match="Invalid fNIRS filter"):
        bandpass_filter_fnirs(signal, fs=10, lowcut=0.1, highcut=7.0)


def test_feature_shapes():
    rng = np.random.default_rng(3)
    eeg = rng.normal(size=(8, 30, 2000)).astype(np.float32)
    fnirs = rng.normal(size=(8, 72, 150)).astype(np.float32)
    eeg_features = extract_eeg_psd_features(eeg, sfreq=200)
    fnirs_features = extract_fnirs_stat_features(fnirs, fs=10)
    assert eeg_features.shape == (8, 120)
    assert fnirs_features.shape == (8, 432)
    assert np.isfinite(eeg_features).all()
    assert np.isfinite(fnirs_features).all()
