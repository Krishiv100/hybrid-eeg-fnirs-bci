"""Train/evaluate GatedHybridBCINet and save reproducible JSON/CSV results."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURES_DIR, RESULTS_DIR, SUBJECTS
from src.deep_models import evaluate_deep_subject
from src.features import extract_eeg_psd_features, extract_fnirs_stat_features
from src.preprocess_eeg import load_and_preprocess_subject_eeg
from src.preprocess_fnirs import load_and_preprocess_subject_fnirs


def run_deep_benchmark(subjects_list, task_type="ma", epochs=120, patience=15):
    task_label = "Mental Arithmetic" if task_type == "ma" else "Motor Imagery"
    subjects = []
    for subject in subjects_list:
        cache_file = FEATURES_DIR / f"sub-{int(subject):02d}_{task_type}_features.npz"
        required = {"X_fnirs_raw", "eeg_feats", "fnirs_feats", "y", "groups"}
        cache = None
        if cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as data:
                if required.issubset(data.files):
                    cache = {key: data[key] for key in required}
        if cache is None:
            X_eeg, y_eeg, groups_eeg = load_and_preprocess_subject_eeg(subject, task_type, return_groups=True)
            X_fnirs, y_fnirs, groups_fnirs = load_and_preprocess_subject_fnirs(subject, task_type, return_groups=True)
            # Groups are returned by both loaders in session order. Verify them
            # as well as labels before computing any features.
            if not np.array_equal(y_eeg, y_fnirs) or not np.array_equal(groups_eeg, groups_fnirs):
                raise ValueError(f"EEG/fNIRS labels or session ordering do not match for subject {subject}.")
            eeg_feats = extract_eeg_psd_features(X_eeg)
            fnirs_feats = extract_fnirs_stat_features(X_fnirs)
            cache = {"X_fnirs_raw": X_fnirs, "eeg_feats": eeg_feats, "fnirs_feats": fnirs_feats, "y": y_eeg, "groups": groups_eeg}
            FEATURES_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_file, **cache)

        result = evaluate_deep_subject(
            cache["eeg_feats"],
            cache["fnirs_feats"],
            cache["X_fnirs_raw"],
            cache["y"],
            epochs=epochs,
            patience=patience,
        )
        subjects.append({"subject": str(subject), "n_trials": int(len(cache["y"])), **result})
        print(
            f"Sub-{int(subject):02d} | EEG {result['EEG']:.2f}% | "
            f"fNIRS {result['fNIRS']:.2f}% | Hybrid {result['Hybrid']:.2f}% | "
            f"best epoch avg {result['mean_best_epoch']:.1f}",
            flush=True,
        )

    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall"]
    summary = {}
    for modality in ["EEG", "fNIRS", "Hybrid"]:
        summary[modality] = {}
        for metric in metrics:
            values = [row["metrics"][modality][metric] for row in subjects]
            summary[modality][f"{metric}_mean"] = float(np.mean(values))
            summary[modality][f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    record = {
        "source": "experiment",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": task_type,
        "task_label": task_label,
        "architecture": "GatedHybridBCINet",
        "protocol": {
            "name": "within_subject_stratified_cv_with_inner_validation_early_stopping",
            "outer_folds": 5,
            "epochs_max": epochs,
            "patience": patience,
            "note": "Trial-level within-subject evaluation; not unseen-subject generalisation.",
        },
        "summary": summary,
        "subjects": subjects,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"deep_{task_type}.json"
    csv_path = RESULTS_DIR / f"deep_{task_type}.csv"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["subject", "modality", *metrics, "mean_best_epoch"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in subjects:
            for modality in ["EEG", "fNIRS", "Hybrid"]:
                writer.writerow({
                    "subject": row["subject"],
                    "modality": modality,
                    **{metric: row["metrics"][modality][metric] for metric in metrics},
                    "mean_best_epoch": row["mean_best_epoch"],
                })
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ma", "mi"], default="ma")
    parser.add_argument("--subjects", nargs="+", default=SUBJECTS[:5])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()
    run_deep_benchmark(args.subjects, args.task, args.epochs, args.patience)


if __name__ == "__main__":
    main()
