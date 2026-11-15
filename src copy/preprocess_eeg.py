"""EEG loading, preprocessing, epoching, and strict event-label mapping."""
from __future__ import annotations

import gc
import re
import warnings
from typing import Mapping

import mne
import numpy as np

from src.config import (
    EEG_BIDS_ROOT,
    EEG_EVENT_LABEL_MAP_MA,
    EEG_EVENT_LABEL_MAP_MI,
    EEG_HIGH_CUT,
    EEG_LOW_CUT,
    EEG_SFREQ,
    EEG_TASK_ENTITY,
    EPOCH_TMAX,
    EPOCH_TMIN,
    MA_SESSIONS,
    MI_SESSIONS,
)


def _normalise_event_name(name: str) -> str:
    """Normalise an annotation name without guessing its class."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def map_event_label(event_name: str, task_type: str) -> int | None:
    """Map known annotation text to the repository's binary label convention.

    MI: left hand=0, right hand=1.
    MA: arithmetic/active=0, baseline/rest=1.

    Unknown labels return None. In particular, opaque markers such as T1/T2
    are deliberately not guessed: inspect the event descriptions and provide
    an explicit mapping if the dataset uses them.
    """
    name = _normalise_event_name(event_name)
    tokens = set(name.split("_"))

    if task_type == "mi":
        if "left" in tokens or "lefthand" in tokens:
            return 0
        if "right" in tokens or "righthand" in tokens:
            return 1
        return None

    active_terms = {"arithmetic", "mental_arithmetic", "active", "task", "calculation"}
    rest_terms = {"baseline", "rest", "idle", "control"}
    if any(term in name for term in active_terms):
        return 0
    if any(term in tokens for term in rest_terms) or "baseline" in name:
        return 1
    return None


def _validate_task_type(task_type: str) -> str:
    task_type = str(task_type).lower().strip()
    if task_type not in {"mi", "ma"}:
        raise ValueError("task_type must be 'mi' (motor imagery) or 'ma' (mental arithmetic).")
    return task_type


def load_and_preprocess_subject_eeg(
    subject: str,
    task_type: str = "mi",
    *,
    event_label_map: Mapping[str, int] | None = None,
    return_groups: bool = False,
):
    """Load all EEG sessions for one subject and return aligned trial epochs.

    Args:
        subject: BIDS subject identifier without the ``sub-`` prefix.
        task_type: ``mi`` or ``ma``.
        event_label_map: Optional explicit mapping from annotation descriptions
            (case-insensitive) to labels 0 or 1. Use this when the dataset uses
            opaque labels such as ``T1`` and ``T2``; do not guess their meaning.
        return_groups: When True, also return a session/group ID per trial. This
            enables leave-one-session-out evaluation.

    Returns:
        ``X, y`` or ``X, y, groups``. X has shape
        ``(trials, EEG channels, samples)`` and is resampled to EEG_SFREQ.
    """
    task_type = _validate_task_type(task_type)
    subject = str(subject).replace("sub-", "").strip()
    sessions = MI_SESSIONS if task_type == "mi" else MA_SESSIONS

    configured_map = event_label_map
    if configured_map is None:
        configured_map = EEG_EVENT_LABEL_MAP_MI if task_type == "mi" else EEG_EVENT_LABEL_MAP_MA
    custom_map = None
    if configured_map:
        custom_map = {_normalise_event_name(k): int(v) for k, v in configured_map.items()}
        if any(v not in (0, 1) for v in custom_map.values()):
            raise ValueError("event_label_map values must be 0 or 1.")

    all_epochs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []

    # Import the BIDS reader only when loading raw recordings. This lets the
    # dashboard demo and pure feature tests start without the optional reader.
    try:
        from mne_bids import BIDSPath, read_raw_bids
    except ImportError as exc:
        raise ImportError("Install mne-bids to load the raw EEG BIDS dataset: pip install mne-bids") from exc

    for session in sessions:
        bids_path = BIDSPath(
            subject=subject,
            session=session,
            task=EEG_TASK_ENTITY,
            run="0",
            datatype="eeg",
            root=EEG_BIDS_ROOT,
        )
        if not bids_path.fpath.exists():
            raise FileNotFoundError(
                f"EEG recording not found for subject={subject}, session={session}: "
                f"{bids_path.fpath}. Check EEG_BIDS_ROOT and EEG_TASK_ENTITY."
            )

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            raw = read_raw_bids(bids_path=bids_path, verbose="ERROR")

        eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, ecg=False, stim=False)
        if len(eeg_picks) == 0:
            raise ValueError(f"No EEG channels found in {bids_path.fpath}.")
        raw.pick(eeg_picks)
        raw.load_data(verbose="ERROR")

        # Verify filter feasibility before applying it.
        original_sfreq = float(raw.info["sfreq"])
        if original_sfreq / 2.0 <= EEG_HIGH_CUT:
            raise ValueError(
                f"Sampling rate {original_sfreq:g} Hz is too low for the configured "
                f"{EEG_HIGH_CUT:g} Hz high cutoff. Change the filter or inspect the data."
            )
        raw.set_eeg_reference(ref_channels="average", projection=False, verbose="ERROR")
        raw.filter(
            l_freq=EEG_LOW_CUT,
            h_freq=EEG_HIGH_CUT,
            method="fir",
            phase="zero",
            verbose="ERROR",
        )
        if not np.isclose(original_sfreq, EEG_SFREQ):
            raw.resample(EEG_SFREQ, npad="auto", verbose="ERROR")

        events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
        if not event_id or len(events) == 0:
            raise ValueError(f"No event annotations found for {bids_path.fpath}.")

        code_to_label: dict[int, int] = {}
        selected_event_id: dict[str, int] = {}
        ignored_names: list[str] = []
        for name, code in event_id.items():
            if custom_map is not None:
                label = custom_map.get(_normalise_event_name(name))
            else:
                label = map_event_label(name, task_type)
            if label is None:
                ignored_names.append(name)
                continue
            code_to_label[int(code)] = int(label)
            selected_event_id[name] = int(code)

        if set(code_to_label.values()) != {0, 1}:
            raise ValueError(
                f"Could not identify both classes for subject={subject}, session={session}. "
                f"Detected annotations={list(event_id.keys())}; recognised labels={code_to_label}. "
                "Inspect scripts/01_inspect_data.py output. If labels are T1/T2, pass an explicit "
                "event_label_map after verifying which marker means which class."
            )

        selected_codes = set(code_to_label)
        selected_events = events[np.isin(events[:, 2], list(selected_codes))]
        epochs = mne.Epochs(
            raw,
            selected_events,
            event_id=selected_event_id,
            tmin=EPOCH_TMIN,
            tmax=EPOCH_TMAX,
            baseline=None,
            preload=True,
            reject_by_annotation=True,
            event_repeated="error",
            verbose="ERROR",
        )
        if len(epochs) == 0:
            raise ValueError(f"No valid EEG epochs remained for subject={subject}, session={session}.")

        data = epochs.get_data(copy=True).astype(np.float32)
        labels = np.asarray([code_to_label[int(code)] for code in epochs.events[:, -1]], dtype=np.int64)
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite values detected in EEG epochs for subject={subject}, session={session}.")
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError(
                f"Both classes are not represented after epoch rejection for subject={subject}, "
                f"session={session}; class counts={np.bincount(labels, minlength=2).tolist()}."
            )

        all_epochs.append(data)
        all_labels.append(labels)
        all_groups.append(np.full(len(labels), session, dtype=str))

        del raw, epochs
        gc.collect()

    X_eeg = np.concatenate(all_epochs, axis=0)
    y = np.concatenate(all_labels, axis=0)
    groups = np.concatenate(all_groups, axis=0)
    if return_groups:
        return X_eeg, y, groups
    return X_eeg, y
