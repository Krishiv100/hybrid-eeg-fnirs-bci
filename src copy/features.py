"""Feature extraction with explicit shape, sampling-rate, and finite-value checks."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from src.config import EEG_SFREQ, FREQ_BANDS


def _validate_tensor(x: np.ndarray, expected_ndim: int, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}-D; received shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    if arr.shape[0] == 0 or any(dim == 0 for dim in arr.shape[1:]):
        raise ValueError(f"{name} has an empty dimension: {arr.shape}.")
    return arr


def extract_eeg_psd_features(X_eeg: np.ndarray, sfreq: float = EEG_SFREQ) -> np.ndarray:
    """Compute log mean PSD features for theta/alpha/beta/gamma per EEG channel.

    Input shape: ``(trials, channels, samples)``.
    Output shape: ``(trials, channels * number_of_bands)``.
    The caller must pass the actual sampling rate; the standard pipeline
    resamples to ``EEG_SFREQ`` in ``preprocess_eeg.py``.
    """
    x = _validate_tensor(X_eeg, 3, "X_eeg")
    if sfreq <= 0:
        raise ValueError("sfreq must be positive.")
    nyquist = sfreq / 2.0
    for band, (low, high) in FREQ_BANDS.items():
        if not (0 <= low < high <= nyquist):
            raise ValueError(f"Frequency band {band}={low}-{high} Hz is incompatible with Nyquist={nyquist} Hz.")

    nperseg = min(int(round(sfreq * 2.0)), x.shape[-1])
    if nperseg < 8:
        raise ValueError(f"EEG epochs are too short for Welch PSD ({x.shape[-1]} samples).")
    frequencies, psd = welch(x, fs=sfreq, nperseg=nperseg, axis=-1)

    features = []
    for _, (low, high) in FREQ_BANDS.items():
        mask = (frequencies >= low) & (frequencies < high)
        if not np.any(mask):
            raise ValueError(f"No Welch frequency bins fall inside {low}-{high} Hz.")
        band_power = np.mean(psd[:, :, mask], axis=-1)
        features.append(np.log10(np.maximum(band_power, 1e-12)))

    result = np.concatenate(features, axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("EEG PSD feature extraction produced non-finite values.")
    return result


def _window_mean_and_slope(segment: np.ndarray, fs: float) -> np.ndarray:
    """Return per-channel window means and slopes measured per second."""
    if segment.shape[-1] < 2:
        raise ValueError("A fNIRS feature window must contain at least two samples.")
    mean_value = np.mean(segment, axis=-1)
    time = np.arange(segment.shape[-1], dtype=np.float64) / fs
    centered_time = time - time.mean()
    denominator = np.sum(centered_time**2)
    if denominator <= 0:
        raise ValueError("Cannot calculate fNIRS slope for a degenerate time window.")
    slope = np.sum(segment * centered_time[None, None, :], axis=-1) / denominator
    return np.concatenate([mean_value, slope], axis=1)


def extract_fnirs_stat_features(X_fnirs: np.ndarray, fs: float = 10.0) -> np.ndarray:
    """Extract mean and slope in early, peak, and full-response windows.

    Input: ``(trials, 72 channels, time_samples)``.
    Output: ``(trials, 72 * 6)`` for a 0-15 second epoch at 10 Hz.
    """
    x = _validate_tensor(X_fnirs, 3, "X_fnirs")
    if fs <= 0:
        raise ValueError("fNIRS sampling rate fs must be positive.")

    def window(start_seconds: float, end_seconds: float) -> np.ndarray:
        start = int(round(start_seconds * fs))
        end = int(round(end_seconds * fs))
        if end > x.shape[-1]:
            raise ValueError(
                f"fNIRS epoch has {x.shape[-1]} samples but window {start_seconds}-{end_seconds}s "
                f"requires {end} samples at fs={fs}."
            )
        return x[:, :, start:end]

    early = _window_mean_and_slope(window(2.0, 7.0), fs)
    peak = _window_mean_and_slope(window(7.0, 12.0), fs)
    full = _window_mean_and_slope(window(5.0, 15.0), fs)
    result = np.concatenate([early, peak, full], axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("fNIRS feature extraction produced non-finite values.")
    return result
