"""Shared real-data benchmark runner used by CLI scripts and the dashboard."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from src.classical_ml import evaluate_subject_modalities
from src.config import FEATURES_DIR, EEG_BIDS_ROOT, FNIRS_RAW_ROOT, RESULTS_DIR
from src.features import extract_eeg_psd_features, extract_fnirs_stat_features
from src.preprocess_eeg import load_and_preprocess_subject_eeg
from src.preprocess_fnirs import load_and_preprocess_subject_fnirs

ProgressCallback = Callable[[int, int, str], None]


def _check_aligned(subject: str, y_eeg, y_fnirs, groups_eeg, groups_fnirs) -> None:
    if len(y_eeg) != len(y_fnirs):
        raise ValueError(
            f"Trial-count mismatch for subject {subject}: EEG={len(y_eeg)}, fNIRS={len(y_fnirs)}."
        )
    if not np.array_equal(y_eeg, y_fnirs):
        mismatch = np.flatnonzero(y_eeg != y_fnirs)[:10].tolist()
        raise ValueError(f"EEG/fNIRS label mismatch for subject {subject}; first differing trial indices={mismatch}.")
    if not np.array_equal(groups_eeg, groups_fnirs):
        mismatch = np.flatnonzero(groups_eeg != groups_fnirs)[:10].tolist()
        raise ValueError(
            f"EEG/fNIRS session-order mismatch for subject {subject}; first differing trial indices={mismatch}."
        )


def _aggregate(subject_results: list[dict]) -> dict:
    model_names = ["Shrinkage_LDA", "SVM_RBF", "Random_Forest"]
    modalities = ["EEG", "fNIRS", "Hybrid"]
    summary: dict = {}
    metric_names = ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall"]
    for model_name in model_names:
        summary[model_name] = {}
        for modality in modalities:
            records = [item["models"][model_name]["metrics"][modality] for item in subject_results]
            summary[model_name][modality] = {}
            for metric in metric_names:
                values = [float(row[metric]) for row in records]
                summary[model_name][modality][f"{metric}_mean"] = float(np.mean(values))
                summary[model_name][modality][f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return summary


def run_classical_benchmark(
    subjects: Sequence[str],
    task_type: str = "ma",
    n_splits: int = 5,
    *,
    progress_callback: ProgressCallback | None = None,
    output_dir: Path | str | None = None,
    use_cache: bool = True,
) -> dict:
    """Run the real preprocessing + nested stacking pipeline and persist results."""
    task_type = str(task_type).lower().strip()
    if task_type not in {"ma", "mi"}:
        raise ValueError("task_type must be 'ma' or 'mi'.")
    subjects = [str(subject).replace("sub-", "").strip() for subject in subjects]
    if not subjects:
        raise ValueError("Select at least one subject.")
    if not EEG_BIDS_ROOT.exists():
        raise FileNotFoundError(f"EEG dataset directory not found: {EEG_BIDS_ROOT}")
    if not FNIRS_RAW_ROOT.exists():
        raise FileNotFoundError(f"fNIRS dataset directory not found: {FNIRS_RAW_ROOT}")

    results: list[dict] = []
    for index, subject in enumerate(subjects, start=1):
        if progress_callback:
            progress_callback(index - 1, len(subjects), f"Loading subject {subject}")

        cache_path = FEATURES_DIR / f"sub-{int(subject):02d}_{task_type}_features.npz"
        if use_cache and cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cached:
                required = {"X_fnirs_raw", "eeg_feats", "fnirs_feats", "y", "groups"}
                if required.issubset(cached.files):
                    eeg_feats = cached["eeg_feats"]
                    fnirs_feats = cached["fnirs_feats"]
                    y = cached["y"]
                    groups = cached["groups"].astype(str)
                else:
                    cache_path = None
        else:
            cache_path = None

        if cache_path is None:
            X_eeg, y_eeg, groups_eeg = load_and_preprocess_subject_eeg(
                subject, task_type=task_type, return_groups=True
            )
            X_fnirs, y_fnirs, groups_fnirs = load_and_preprocess_subject_fnirs(
                subject, task_type=task_type, return_groups=True
            )
            _check_aligned(subject, y_eeg, y_fnirs, groups_eeg, groups_fnirs)
            y = y_eeg
            groups = groups_eeg
            eeg_feats = extract_eeg_psd_features(X_eeg)
            fnirs_feats = extract_fnirs_stat_features(X_fnirs)
            FEATURES_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                FEATURES_DIR / f"sub-{int(subject):02d}_{task_type}_features.npz",
                X_eeg_raw=X_eeg,
                X_fnirs_raw=X_fnirs,
                eeg_feats=eeg_feats,
                fnirs_feats=fnirs_feats,
                y=y,
                groups=groups,
            )

        if len(y) != len(eeg_feats) or len(y) != len(fnirs_feats):
            raise ValueError(f"Cached feature trial-count mismatch for subject {subject}.")
        if not np.isfinite(eeg_feats).all() or not np.isfinite(fnirs_feats).all():
            raise ValueError(f"Cached features contain NaN/Inf for subject {subject}; delete its cache and reprocess.")

        if progress_callback:
            progress_callback(index - 1, len(subjects), f"Evaluating subject {subject}")
        model_results = evaluate_subject_modalities(eeg_feats, fnirs_feats, y, n_splits=n_splits)
        results.append(
            {
                "subject": subject,
                "n_trials": int(len(y)),
                "session_counts": {str(group): int(np.sum(groups == group)) for group in np.unique(groups)},
                "models": model_results,
            }
        )
        if progress_callback:
            progress_callback(index, len(subjects), f"Completed subject {subject}")

    record = {
        "source": "experiment",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": task_type,
        "task_label": "Mental Arithmetic" if task_type == "ma" else "Motor Imagery",
        "dataset": {
            "eeg_root": str(EEG_BIDS_ROOT),
            "fnirs_root": str(FNIRS_RAW_ROOT),
            "n_subjects": len(subjects),
            "subjects": subjects,
        },
        "protocol": {
            "name": f"within_subject_nested_stratified_{n_splits}fold_stacking",
            "outer_folds": n_splits,
            "stacking": "three-fold out-of-fold LogisticRegression meta-learner",
            "note": "Trial-level within-subject results; not unseen-subject generalisation.",
        },
        "summary": _aggregate(results),
        "subjects": results,
    }

    destination = Path(output_dir) if output_dir else RESULTS_DIR
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / f"classical_{task_type}.json"
    csv_path = destination / f"classical_{task_type}.csv"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["subject", "model", "modality", "accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall"],
        )
        writer.writeheader()
        for subject_record in results:
            for model_name, model_result in subject_record["models"].items():
                for modality, metric_values in model_result["metrics"].items():
                    writer.writerow(
                        {
                            "subject": subject_record["subject"],
                            "model": model_name,
                            "modality": modality,
                            **{key: metric_values[key] for key in ("accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall")},
                        }
                    )

    record["artifacts"] = {"json": str(json_path), "csv": str(csv_path)}
    if progress_callback:
        progress_callback(len(subjects), len(subjects), "Benchmark complete")
    return record
