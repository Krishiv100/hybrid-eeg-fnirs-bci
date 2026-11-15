"""fNIRS intensity-to-haemoglobin conversion and trial preprocessing."""
from __future__ import annotations

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt

from src.config import (
    FNIRS_BASELINE_SECONDS,
    FNIRS_DPF,
    FNIRS_EPOCH_TMAX,
    FNIRS_HIGH_CUT,
    FNIRS_LOW_CUT,
    FNIRS_RAW_ROOT,
    FNIRS_SOURCE_DETECTOR_DISTANCE_CM,
    FNIRS_SFREQ_FALLBACK,
    MA_SESSIONS,
    MI_SESSIONS,
)


def modified_beer_lambert_law(
    raw_intensity: np.ndarray,
    *,
    dpf: float = FNIRS_DPF,
    distance_cm: float = FNIRS_SOURCE_DETECTOR_DISTANCE_CM,
) -> np.ndarray:
    """Convert paired 760/850-nm intensities to HbO/HbR concentration changes.

    Channel ordering and extinction coefficients are retained from the original
    project. Confirm the actual wavelength/channel metadata in the dataset
    before interpreting the output quantitatively.
    """
    values = np.asarray(raw_intensity, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 72:
        raise ValueError(f"Expected fNIRS intensity shape (samples, 72), received {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("Raw fNIRS intensity contains NaN or infinite values.")
    if np.any(values <= 0):
        raise ValueError("Raw optical intensity must be strictly positive for the logarithm in MBLL.")
    if dpf <= 0 or distance_cm <= 0:
        raise ValueError("DPF and source-detector distance must be positive.")

    # This preserves the original project's assumed order: first 36 channels
    # at 760 nm, followed by 36 channels at 850 nm.
    i0 = np.mean(values, axis=0, keepdims=True)
    delta_od = -np.log10(values / i0)
    dod_760 = delta_od[:, :36]
    dod_850 = delta_od[:, 36:]

    extinction = np.array(
        [
            [1.4866, 3.8437],
            [2.5264, 1.7986],
        ],
        dtype=np.float64,
    )
    conversion = np.linalg.inv(extinction) / (dpf * distance_cm)
    hbo = conversion[0, 0] * dod_760 + conversion[0, 1] * dod_850
    hbr = conversion[1, 0] * dod_760 + conversion[1, 1] * dod_850
    result = np.concatenate([hbo, hbr], axis=1)
    if not np.isfinite(result).all():
        raise ValueError("MBLL conversion produced non-finite values; inspect raw intensity channels.")
    return result.astype(np.float32)


def bandpass_filter_fnirs(
    data: np.ndarray,
    fs: float = FNIRS_SFREQ_FALLBACK,
    lowcut: float = FNIRS_LOW_CUT,
    highcut: float = FNIRS_HIGH_CUT,
    order: int = 3,
) -> np.ndarray:
    """Apply a numerically stable zero-phase Butterworth band-pass filter."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("fNIRS data must have shape (samples, channels).")
    if not np.isfinite(x).all():
        raise ValueError("fNIRS signal contains NaN or infinite values before filtering.")
    if fs <= 0 or not (0 < lowcut < highcut < fs / 2.0):
        raise ValueError(
            f"Invalid fNIRS filter: require 0 < lowcut < highcut < Nyquist; "
            f"got low={lowcut}, high={highcut}, fs={fs}."
        )
    if x.shape[0] < 30:
        raise ValueError(f"Signal is too short for stable zero-phase filtering ({x.shape[0]} samples).")
    sos = butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    try:
        filtered = sosfiltfilt(sos, x, axis=0)
    except ValueError as exc:
        raise ValueError(f"Could not filter fNIRS recording: {exc}") from exc
    return filtered.astype(np.float32)


def _load_mat_struct(path, key: str):
    if not path.exists():
        raise FileNotFoundError(f"Required fNIRS MAT file not found: {path}")
    loaded = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    if key not in loaded:
        raise KeyError(f"Variable '{key}' not found in {path}. Available: {list(loaded.keys())}")
    return np.atleast_1d(loaded[key])


def load_and_preprocess_subject_fnirs(
    subject: str,
    task_type: str = "mi",
    fnirs_tmax: float = FNIRS_EPOCH_TMAX,
    *,
    return_groups: bool = False,
):
    """Load three sessions of fNIRS for one subject.

    Incomplete end-of-recording trials and trials without a pre-stimulus
    baseline are rejected with a clear error rather than padded with repeated
    samples or assigned a NaN baseline. This is deliberately strict so EEG and
    fNIRS trial alignment can be checked explicitly by the caller.
    """
    task_type = str(task_type).lower().strip()
    if task_type not in {"mi", "ma"}:
        raise ValueError("task_type must be 'mi' or 'ma'.")
    if fnirs_tmax <= 0:
        raise ValueError("fnirs_tmax must be positive.")

    subject = str(subject).replace("sub-", "").strip()
    subject_dir = FNIRS_RAW_ROOT / f"subject {int(subject):02d}"
    cnt_entries = _load_mat_struct(subject_dir / "cnt.mat", "cnt")
    mrk_entries = _load_mat_struct(subject_dir / "mrk.mat", "mrk")

    session_indices = [0, 2, 4] if task_type == "mi" else [1, 3, 5]
    session_names = MI_SESSIONS if task_type == "mi" else MA_SESSIONS
    all_epochs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []

    for order, index in enumerate(session_indices):
        try:
            cnt = cnt_entries[index]
            mrk = mrk_entries[index]
        except IndexError as exc:
            raise ValueError(f"MAT files do not contain expected session index {index} for subject {subject}.") from exc

        fs = float(getattr(cnt, "fs", FNIRS_SFREQ_FALLBACK))
        intensity = np.asarray(cnt.x)
        if intensity.ndim != 2:
            raise ValueError(f"Expected cnt.x to be 2-D for subject={subject}, session={session_names[order]}; got {intensity.shape}.")
        hb = modified_beer_lambert_law(intensity)
        hb_filtered = bandpass_filter_fnirs(hb, fs=fs)

        marker_times_ms = np.atleast_1d(np.asarray(mrk.time, dtype=np.float64)).reshape(-1)
        marker_matrix = np.asarray(mrk.y)
        if marker_matrix.ndim != 2:
            raise ValueError(f"Expected mrk.y to be 2-D for subject={subject}, session={session_names[order]}.")
        if marker_matrix.shape[1] == marker_times_ms.size:
            labels = np.argmax(marker_matrix, axis=0).astype(np.int64)
        elif marker_matrix.shape[0] == marker_times_ms.size:
            labels = np.argmax(marker_matrix, axis=1).astype(np.int64)
        else:
            raise ValueError(
                f"Marker count mismatch for subject={subject}, session={session_names[order]}: "
                f"{marker_times_ms.size} times vs y shape {marker_matrix.shape}."
            )
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError(
                f"Both fNIRS classes are not present in subject={subject}, session={session_names[order]}; "
                f"class counts={np.bincount(labels, minlength=2).tolist()}."
            )

        epoch_samples = int(round(fnirs_tmax * fs))
        baseline_samples = int(round(FNIRS_BASELINE_SECONDS * fs))
        session_epochs: list[np.ndarray] = []
        kept_labels: list[int] = []
        for trial_index, (time_ms, label) in enumerate(zip(marker_times_ms, labels)):
            onset = int(round(time_ms * fs / 1000.0))
            base_start = onset - baseline_samples
            end = onset + epoch_samples
            if base_start < 0:
                raise ValueError(
                    f"Insufficient pre-stimulus baseline for subject={subject}, "
                    f"session={session_names[order]}, trial={trial_index}; onset sample={onset}."
                )
            if end > hb_filtered.shape[0]:
                raise ValueError(
                    f"Trial exceeds fNIRS recording bounds for subject={subject}, "
                    f"session={session_names[order]}, trial={trial_index}; "
                    f"end={end}, recording_samples={hb_filtered.shape[0]}. "
                    "Do not edge-pad this trial; reconcile or remove the corresponding EEG/fNIRS trial."
                )
            baseline = np.mean(hb_filtered[base_start:onset, :], axis=0, keepdims=True)
            if baseline.shape[0] != 1 or not np.isfinite(baseline).all():
                raise ValueError(f"Invalid fNIRS baseline for subject={subject}, session={session_names[order]}, trial={trial_index}.")
            segment = hb_filtered[onset:end, :] - baseline
            if segment.shape[0] != epoch_samples:
                raise RuntimeError("Internal fNIRS epoch length mismatch.")
            session_epochs.append(segment.T.astype(np.float32))
            kept_labels.append(int(label))

        all_epochs.append(np.stack(session_epochs, axis=0))
        all_labels.append(np.asarray(kept_labels, dtype=np.int64))
        all_groups.append(np.full(len(kept_labels), session_names[order], dtype=str))

    X_fnirs = np.concatenate(all_epochs, axis=0)
    y = np.concatenate(all_labels, axis=0)
    groups = np.concatenate(all_groups, axis=0)
    if not np.isfinite(X_fnirs).all():
        raise ValueError(f"Non-finite values detected in fNIRS epochs for subject={subject}.")
    if return_groups:
        return X_fnirs, y, groups
    return X_fnirs, y
